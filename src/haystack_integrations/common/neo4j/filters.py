# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Haystack metadata filters -> Neo4j Cypher ``WHERE`` expressions.

Two steps:

1. ``FilterParser`` parses a Haystack filter dictionary into a small syntax tree of ``LogicalOp`` and ``ComparisonOp``
   nodes. It knows nothing about Neo4j.
2. ``Neo4jQueryConverter`` walks that tree and builds a Cypher expression plus its query parameters.

```python
filters = {
    "operator": "OR",
    "conditions": [
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.type", "operator": "==", "value": "news"},
                {"field": "meta.likes", "operator": "!=", "value": 100},
            ],
        },
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.type", "operator": "==", "value": "blog"},
                {"field": "meta.likes", "operator": ">=", "value": 500},
            ],
        },
    ],
}
query, params = Neo4jQueryConverter("doc").convert(FilterParser().parse(filters))
# query:  ((doc.type = $fv_type AND doc.likes <> $fv_likes) OR (doc.type = $fv_type_1 AND doc.likes >= $fv_likes_1))
# params: {"fv_type": "news", "fv_likes": 100, "fv_type_1": "blog", "fv_likes_1": 500}
```

Values are always sent as query parameters, so the Neo4j driver handles type conversion.

Ported from the community ``neo4j-haystack`` package (``neo4j_haystack.metadata_filter``).
"""

import re
from collections import namedtuple
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, ClassVar, Union

from haystack_integrations.common.neo4j.errors import Neo4jFilterParserError

FilterType = dict[str, Any]

FieldValuePrimitive = Union[int, float, str, bool]  # noqa: UP007
FieldValueType = Union[FieldValuePrimitive, Iterable[FieldValuePrimitive]]  # noqa: UP007

LogicalOpsTuple = namedtuple("LogicalOpsTuple", "OP_AND, OP_OR, OP_NOT")
LOGICAL_OPS = LogicalOpsTuple("AND", "OR", "NOT")

ComparisonOpsTuple = namedtuple(
    "ComparisonOpsTuple", "OP_EQ, OP_NEQ, OP_IN, OP_NIN, OP_GT, OP_GTE, OP_LT, OP_LTE, OP_EXISTS"
)
COMPARISON_OPS = ComparisonOpsTuple("==", "!=", "in", "not in", ">", ">=", "<", "<=", "exists")

OP_AND, OP_OR, OP_NOT = LOGICAL_OPS
OP_EQ, OP_NEQ, OP_IN, OP_NIN, OP_GT, OP_GTE, OP_LT, OP_LTE, OP_EXISTS = COMPARISON_OPS

# Haystack filter fields name meta keys as "meta.<key>"; the store keeps meta keys as top-level node properties.
_META_PREFIX = "meta."
_SIMPLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class OpType(StrEnum):
    LOGICAL = "logical"
    COMPARISON = "comparison"
    UNKNOWN = "unknown"

    @staticmethod
    def from_op(op: str | None) -> "OpType":
        if op in LOGICAL_OPS:
            return OpType.LOGICAL
        if op in COMPARISON_OPS:
            return OpType.COMPARISON
        return OpType.UNKNOWN


# ---------------------------------------------------------------------------------------------------- syntax tree


class AST:
    """Base class for filter syntax tree nodes. ``descriptor`` names the converter method that handles the node."""

    @property
    def descriptor(self) -> str:
        return type(self).__name__.lower()


class LogicalOp(AST):
    """A logical operator ("AND", "OR", "NOT") and its operands (other ``AST`` nodes)."""

    def __init__(self, operands: Sequence[AST], op: str):
        if OpType.from_op(op) != OpType.LOGICAL:
            msg = f"The '{op}' logical operator is not supported. Consider using one of: {LOGICAL_OPS}."
            raise Neo4jFilterParserError(msg)
        self.operands = operands
        self.op = op

    @property
    def descriptor(self) -> str:
        return "logical_op"

    def __repr__(self) -> str:
        return f"<LogicalOp {self.op=}, {self.operands=}>"


class ComparisonOp(AST):
    """A comparison such as ``age == 20``: a field name, an operator and a value."""

    def __init__(self, field_name: str, op: str, field_value: FieldValueType):
        if OpType.from_op(op) != OpType.COMPARISON:
            msg = f"The '{op}' comparison operator is not supported. Consider using one of: {COMPARISON_OPS}."
            raise Neo4jFilterParserError(msg)
        self.field_name = field_name
        self.op = op
        self.field_value = field_value

    @property
    def descriptor(self) -> str:
        return "comparison_op"

    def __repr__(self) -> str:
        return f"<ComparisonOp {self.field_name=}, {self.op=}, {self.field_value=}>"


OperatorAST = Union[ComparisonOp, LogicalOp]  # noqa: UP007


class FilterParser:
    """
    Parses a Haystack metadata filter (see https://docs.haystack.deepset.ai/docs/metadata-filtering) into a tree of
    ``LogicalOp`` / ``ComparisonOp`` nodes. It does not depend on Neo4j.
    """

    def comparison_op(self, field_name: str, op: str, field_value: FieldValueType) -> ComparisonOp:
        return ComparisonOp(field_name, op, field_value)

    def logical_op(self, op: str, operands: Sequence[AST]) -> LogicalOp:
        return LogicalOp(operands, op)

    def combine(self, *operands: OperatorAST | None, default_op: str = OP_AND) -> OperatorAST | None:
        """Join the non-empty operands with ``default_op``. Returns the operand itself if there is only one."""
        valid_operands = [op for op in operands if op]
        if not valid_operands:
            return None
        return valid_operands[0] if len(valid_operands) == 1 else self.logical_op(default_op, valid_operands)

    def parse(self, filters: FilterType) -> OperatorAST:
        """Parse ``filters`` into a syntax tree and return its root node."""
        return self._parse_tree(filters)

    def _parse_tree(self, filters: FilterType) -> OperatorAST:
        if not isinstance(filters, dict):
            msg = "Filter must be a dictionary."
            raise Neo4jFilterParserError(msg)
        if "operator" not in filters:
            msg = "`operator` must be present in both comparison and logic dictionaries."
            raise Neo4jFilterParserError(msg)

        operator = filters["operator"]
        op_type = OpType.from_op(operator)
        if op_type == OpType.LOGICAL:
            return self._parse_logical_op(filters)
        if op_type == OpType.COMPARISON:
            return self._parse_comparison_op(filters)
        msg = (
            f"Unknown operator({operator}) in filter dictionary. Should be either "
            f"comparison({COMPARISON_OPS}) or logical({LOGICAL_OPS})"
        )
        raise Neo4jFilterParserError(msg)

    def _parse_comparison_op(self, filters: FilterType) -> ComparisonOp:
        field_name = filters.get("field")
        if not field_name:
            msg = f"`field` is mandatory in comparison filter dictionary: `{filters}`."
            raise Neo4jFilterParserError(msg)
        if "value" not in filters:
            msg = f"`value` is mandatory in comparison filter dictionary: `{filters}`."
            raise Neo4jFilterParserError(msg)
        operator, value = filters["operator"], filters["value"]
        _validate_value(operator, value)
        return self.comparison_op(field_name, operator, value)

    def _parse_logical_op(self, filters: FilterType) -> LogicalOp:
        conditions = filters.get("conditions")
        if not conditions or not isinstance(conditions, list):
            msg = "Can not parse logical operator with empty or absent conditions"
            raise Neo4jFilterParserError(msg)
        operands: list[AST] = [self._parse_tree(condition) for condition in conditions]
        return self.logical_op(filters["operator"], operands)


def _validate_value(operator: str, value: Any) -> None:
    """Reject the values Haystack's filter rules don't allow (same rules as Haystack's InMemoryDocumentStore)."""
    if operator in (OP_IN, OP_NIN) and not isinstance(value, list):
        msg = f"Filter value for '{operator}' must be a list, got {type(value).__name__}: {value!r}."
        raise Neo4jFilterParserError(msg)
    if operator in (OP_GT, OP_GTE, OP_LT, OP_LTE):
        if isinstance(value, list):
            msg = f"Filter value for '{operator}' can't be a list: {value!r}."
            raise Neo4jFilterParserError(msg)
        if isinstance(value, str):
            try:
                datetime.fromisoformat(value)
            except ValueError as err:
                msg = f"Filter value for '{operator}' must be a number or an ISO 8601 date string, got {value!r}."
                raise Neo4jFilterParserError(msg) from err


# ---------------------------------------------------------------------------------------------------- Cypher


@dataclass
class CypherFieldParam:
    field_name: str
    field_param_name: str
    field_param_ref: str
    field_value: Any
    op: str | None


@dataclass
class CypherQueryExpression:
    query: str
    params: dict[str, Any] = field(default_factory=dict)


class Neo4jQueryConverter:
    """
    Converts a filter syntax tree (from ``FilterParser``) into a Cypher expression for a ``WHERE`` clause, plus the
    query parameters it references. Each node type is handled by ``visit_<descriptor>``.

    Field names: a leading ``meta.`` is dropped, because the store keeps meta keys as top-level node properties.
    Names that are not plain identifiers (e.g. flattened nested meta like ``a.b``) are quoted with backticks.

    Missing properties follow Haystack's rules (like Python's ``None``): ``!=`` and ``not in`` match nodes without
    the property, the other comparisons don't, and ``NOT`` treats "unknown" as false before negating. Cypher on its
    own would drop those nodes (``null`` comparisons). ``include_null_values_when_not_equal=False`` restores the old
    community-package behaviour for ``!=`` / ``not in``.
    """

    COMPARISON_MAPPING: ClassVar[dict[str, str]] = {
        OP_EQ: "=",
        OP_NEQ: "<>",
        OP_GT: ">",
        OP_GTE: ">=",
        OP_LT: "<",
        OP_LTE: "<=",
    }
    LOGICAL_MAPPING: ClassVar[dict[str, str]] = {OP_AND: "AND", OP_OR: "OR", OP_NOT: "NOT"}
    EMPTY_EXPR = ""

    def __init__(self, field_name_prefix: str | None = None, include_null_values_when_not_equal: bool = True):
        """
        :param field_name_prefix: Variable that holds the node in the query, e.g. ``"doc"`` gives ``doc.age = ...``.
        :param include_null_values_when_not_equal: Absent properties count as "not equal" for ``!=`` / ``not in``.
        """
        self._field_name_prefix = field_name_prefix
        self._include_null_values_when_not_equal = include_null_values_when_not_equal
        self._params: dict[str, Any] = {}

    def convert(self, op_tree: AST) -> tuple[str, dict[str, Any]]:
        """Return the Cypher expression for ``op_tree`` and the parameters it uses."""
        self._params = {}
        cypher_query = self.visit(op_tree)
        return cypher_query, self._params

    def visit(self, node: AST) -> str:
        visitor = getattr(self, f"visit_{node.descriptor}", None)
        if visitor is None:
            msg = f"No visit_{node.descriptor} method"
            raise Neo4jFilterParserError(msg)
        return visitor(node)

    def visit_logical_op(self, node: LogicalOp) -> str:
        operands = [self.visit(operand) for operand in node.operands]
        if node.op == OP_NOT:
            # Cypher: NOT null is null (row dropped). Haystack: a comparison on a missing field is false,
            # so NOT makes it true.
            operands = [f"coalesce({operand}, false)" for operand in operands]
            return self._wrap_in_parentheses(*operands, join_operator="AND", prefix_expr="NOT ")
        return self._wrap_in_parentheses(*operands, join_operator=self.LOGICAL_MAPPING[node.op])

    def visit_comparison_op(self, node: ComparisonOp) -> str:
        field_param = self._field_param(node)

        if node.op == OP_EXISTS:
            cypher_expr = self._op_exists(field_param)
        elif node.op in (OP_EQ, OP_NEQ) and node.field_value is None:
            # `x = null` is never true in Cypher; Haystack means "missing" / "present".
            cypher_expr = CypherQueryExpression(f"{field_param.field_name} IS {'' if node.op == OP_EQ else 'NOT '}NULL")
        elif node.op == OP_NEQ:
            cypher_expr = self._op_neq(field_param)
        elif node.op == OP_IN:
            cypher_expr = self._op_in(field_param)
        elif node.op == OP_NIN:
            cypher_expr = self._op_nin(field_param)
        else:
            cypher_expr = self._op_default(field_param)

        self._params.update(cypher_expr.params)
        return cypher_expr.query

    def _field_is_null_expr(self, param: CypherFieldParam) -> str:
        return f"{param.field_name} IS NULL" if self._include_null_values_when_not_equal else self.EMPTY_EXPR

    def _op_exists(self, param: CypherFieldParam) -> CypherQueryExpression:
        return CypherQueryExpression(f"{param.field_name} {'IS NOT' if param.field_value else 'IS'} NULL")

    def _op_neq(self, param: CypherFieldParam) -> CypherQueryExpression:
        query = self._wrap_in_parentheses(
            f"{param.field_name} {param.op} {param.field_param_ref}",
            self._field_is_null_expr(param),
            join_operator="OR",
        )
        return self._cypher_expression(query, param)

    def _op_in(self, param: CypherFieldParam) -> CypherQueryExpression:
        # A list property matches when any of its elements is in the filter value.
        return self._cypher_expression(
            f"CASE valueType({param.field_name}) STARTS WITH 'LIST' "
            f"WHEN true THEN any(val IN {param.field_name} WHERE val IN {param.field_param_ref}) "
            f"ELSE {param.field_name} IN {param.field_param_ref} END",
            param,
        )

    def _op_nin(self, param: CypherFieldParam) -> CypherQueryExpression:
        query = self._wrap_in_parentheses(
            (
                f"CASE valueType({param.field_name}) STARTS WITH 'LIST' "
                f"WHEN true THEN any(val IN {param.field_name} WHERE NOT val IN {param.field_param_ref}) "
                f"ELSE NOT {param.field_name} IN {param.field_param_ref} END"
            ),
            self._field_is_null_expr(param),
            join_operator="OR",
        )
        return self._cypher_expression(query, param)

    def _op_default(self, param: CypherFieldParam) -> CypherQueryExpression:
        return self._cypher_expression(f"{param.field_name} {param.op} {param.field_param_ref}", param)

    def _cypher_expression(self, query: str, field_param: CypherFieldParam) -> CypherQueryExpression:
        return CypherQueryExpression(query, {field_param.field_param_name: field_param.field_value})

    def _wrap_in_parentheses(
        self, *cypher_expressions: str, join_operator: str = "AND", prefix_expr: str | None = None
    ) -> str:
        valid = [expr for expr in cypher_expressions if expr]
        result = valid[0] if len(valid) == 1 else f"({f' {join_operator} '.join(valid)})"
        return f"{prefix_expr}{result}" if prefix_expr else result

    def _field_param(self, node: ComparisonOp) -> CypherFieldParam:
        field_name = node.field_name
        if field_name.startswith(_META_PREFIX):
            field_name = field_name[len(_META_PREFIX) :]

        quoted = field_name if _SIMPLE_NAME.match(field_name) else "`" + field_name.replace("`", "``") + "`"
        param_name = self._generate_param_name(re.sub(r"\W", "_", field_name))

        return CypherFieldParam(
            field_name=f"{self._field_name_prefix}.{quoted}" if self._field_name_prefix else quoted,
            field_param_name=param_name,
            field_param_ref=f"${param_name}",
            field_value=self._normalize_field_type(node.field_value),
            op=self.COMPARISON_MAPPING.get(node.op),
        )

    def _normalize_field_type(self, field_value: Any) -> Any:
        # The driver does not accept Python sets.
        if isinstance(field_value, set):
            return sorted(field_value)
        return field_value

    def _generate_param_name(self, field_name: str) -> str:
        """``fv_<field>``, with ``_1``, ``_2``... appended when the same field appears more than once."""
        i = 0
        param_name = f"fv_{field_name}"
        while param_name in self._params:
            i += 1
            param_name = f"fv_{field_name}_{i}"
        return param_name
