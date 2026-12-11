# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Unit tests for the Haystack filter -> Cypher conversion (no database needed).

Ported from the community neo4j-haystack package (tests/neo4j_haystack/metadata_filter/test_filters.py, all 32
cases). Cases that changed on purpose for Haystack 3 compatibility are marked "changed:".
"""

from contextlib import AbstractContextManager
from contextlib import nullcontext as does_not_raise
from dataclasses import dataclass, field
from typing import Any, Literal

import pytest
from haystack.errors import FilterError

from haystack_integrations.common.neo4j.errors import Neo4jFilterParserError
from haystack_integrations.common.neo4j.filters import FilterParser, FilterType, Neo4jQueryConverter


@dataclass
class Case:
    id: str
    filters: FilterType
    cypher_query: str = field(default="")
    params: dict[str, Any] = field(default_factory=dict)
    expectation: AbstractContextManager = field(default_factory=does_not_raise)

    def as_param(self):
        return pytest.param(self.filters, self.cypher_query, self.params, self.expectation, id=self.id)


def in_comparison_cypher(field_name: str, op: Literal["IN", "NOT IN"], field_param_name: str, prefix="doc"):
    """A helper function to generate "IN / NOT IN" Cypher statement"""

    not_expr = "NOT " if op == "NOT IN" else ""
    return (
        f"CASE valueType({prefix}.{field_name}) STARTS WITH 'LIST' "
        f"WHEN true THEN any(val IN {prefix}.{field_name} WHERE {not_expr}val IN {field_param_name}) "
        f"ELSE {not_expr}{prefix}.{field_name} IN {field_param_name} END"
    )


TEST_CASES = [
    Case(
        "== str",
        filters={"field": "name", "operator": "==", "value": "test"},
        cypher_query="doc.name = $fv_name",
        params={"fv_name": "test"},
    ),
    Case(
        "== num",
        filters={"field": "num", "operator": "==", "value": 11},
        cypher_query="doc.num = $fv_num",
        params={"fv_num": 11},
    ),
    Case(
        "== bool",
        filters={"field": "flag", "operator": "==", "value": True},
        cypher_query="doc.flag = $fv_flag",
        params={"fv_flag": True},
    ),
    Case(
        "!= num",
        filters={"field": "num", "operator": "!=", "value": 10},
        cypher_query="(doc.num <> $fv_num OR doc.num IS NULL)",  # changed: missing = not equal
        params={"fv_num": 10},
    ),
    Case(
        "!= str",
        filters={"field": "name", "operator": "!=", "value": "test"},
        cypher_query="(doc.name <> $fv_name OR doc.name IS NULL)",  # changed: missing = not equal
        params={"fv_name": "test"},
    ),
    Case(
        "!= bool",
        filters={"field": "flag", "operator": "!=", "value": False},
        cypher_query="(doc.flag <> $fv_flag OR doc.flag IS NULL)",  # changed: missing = not equal
        params={"fv_flag": False},
    ),
    Case(
        "> num",
        filters={"field": "num", "operator": ">", "value": 10},
        cypher_query="doc.num > $fv_num",
        params={"fv_num": 10},
    ),
    Case(
        ">= num",
        filters={"field": "num", "operator": ">=", "value": 10},
        cypher_query="doc.num >= $fv_num",
        params={"fv_num": 10},
    ),
    Case(
        "< num",
        filters={"field": "num", "operator": "<", "value": 10},
        cypher_query="doc.num < $fv_num",
        params={"fv_num": 10},
    ),
    Case(
        "<= num",
        filters={"field": "num", "operator": "<=", "value": 10},
        cypher_query="doc.num <= $fv_num",
        params={"fv_num": 10},
    ),
    Case(
        "in str_list",
        filters={"field": "name", "operator": "in", "value": ["test1", "test2"]},
        cypher_query=in_comparison_cypher("name", "IN", "$fv_name"),
        params={"fv_name": ["test1", "test2"]},
    ),
    Case(
        "in number_list",
        filters={"field": "num", "operator": "in", "value": [1, 2]},
        cypher_query=in_comparison_cypher("num", "IN", "$fv_num"),
        params={"fv_num": [1, 2]},
    ),
    Case(
        "in number_set",
        filters={"field": "num", "operator": "in", "value": {2, 1}},
        expectation=pytest.raises(FilterError),  # changed: Haystack requires a list
    ),
    Case(
        "not in str_list",
        filters={"field": "name", "operator": "not in", "value": ["test1", "test2"]},
        cypher_query=f"({in_comparison_cypher('name', 'NOT IN', '$fv_name')} OR doc.name IS NULL)",  # changed
        params={"fv_name": ["test1", "test2"]},
    ),
    Case(
        "not in num_set",
        filters={"field": "num", "operator": "not in", "value": {5, 2}},
        expectation=pytest.raises(FilterError),  # changed: Haystack requires a list
    ),
    Case(
        "not in num_tuple",
        filters={"field": "num", "operator": "not in", "value": (1, 2)},
        expectation=pytest.raises(FilterError),  # changed: Haystack requires a list
    ),
    Case(
        "exists true",
        filters={"field": "name", "operator": "exists", "value": True},
        cypher_query="doc.name IS NOT NULL",
    ),
    Case(
        "exists false", filters={"field": "name", "operator": "exists", "value": False}, cypher_query="doc.name IS NULL"
    ),
    Case(
        "AND many_operands",
        filters={
            "operator": "AND",
            "conditions": [
                {"field": "type", "operator": "==", "value": "article"},
                {"field": "rating", "operator": ">=", "value": 3},
            ],
        },
        cypher_query="(doc.type = $fv_type AND doc.rating >= $fv_rating)",
        params={"fv_type": "article", "fv_rating": 3},
    ),
    Case(
        "AND single_operand",
        filters={
            "operator": "AND",
            "conditions": [
                {"field": "rating", "operator": "==", "value": 3},
            ],
        },
        cypher_query="doc.rating = $fv_rating",
        params={"fv_rating": 3},
    ),
    Case(
        "OR many_operands",
        filters={
            "operator": "OR",
            "conditions": [
                {"field": "type", "operator": "==", "value": "article"},
                {"field": "rating", "operator": ">=", "value": 3},
            ],
        },
        cypher_query="(doc.type = $fv_type OR doc.rating >= $fv_rating)",
        params={"fv_type": "article", "fv_rating": 3},
    ),
    Case(
        "OR single_operand",
        filters={
            "operator": "OR",
            "conditions": [
                {"field": "type", "operator": "==", "value": "article"},
            ],
        },
        cypher_query="doc.type = $fv_type",
        params={"fv_type": "article"},
    ),
    Case(
        "meta_prefix_is_dropped",  # changed: meta keys are top-level node properties
        filters={
            "operator": "AND",
            "conditions": [
                {"field": "meta.type", "operator": "==", "value": "article"},
                {"field": "meta.rating", "operator": ">=", "value": 3},
                {"field": "likes", "operator": ">", "value": 100},
            ],
        },
        cypher_query="(doc.type = $fv_type AND doc.rating >= $fv_rating AND doc.likes > $fv_likes)",
        params={"fv_type": "article", "fv_rating": 3, "fv_likes": 100},
    ),
    Case(
        "complex_query",
        filters={
            "operator": "AND",
            "conditions": [
                {"field": "type", "operator": "==", "value": "article"},
                {"field": "year", "operator": ">=", "value": 2015},
                {"field": "year", "operator": "<", "value": 2021},
                {"field": "rating", "operator": ">=", "value": 3},
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "genre", "operator": "in", "value": ["economy", "politics"]},
                        {"field": "publisher", "operator": "==", "value": "nytimes"},
                    ],
                },
            ],
        },
        cypher_query=(
            "(doc.type = $fv_type AND doc.year >= $fv_year AND doc.year < $fv_year_1 AND doc.rating >= $fv_rating AND"
            f" ({in_comparison_cypher('genre', 'IN', '$fv_genre')} OR doc.publisher = $fv_publisher))"
        ),
        params={
            "fv_type": "article",
            "fv_year": 2015,
            "fv_year_1": 2021,
            "fv_rating": 3,
            "fv_genre": ["economy", "politics"],
            "fv_publisher": "nytimes",
        },
    ),
    Case(
        "logical_operators_same_level",
        filters={
            "operator": "OR",
            "conditions": [
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "type", "operator": "==", "value": "news"},
                        {"field": "likes", "operator": "<", "value": 100},
                    ],
                },
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "type", "operator": "==", "value": "blog"},
                        {"field": "likes", "operator": ">=", "value": 500},
                    ],
                },
            ],
        },
        cypher_query=(
            "((doc.type = $fv_type AND doc.likes < $fv_likes) OR (doc.type = $fv_type_1 AND doc.likes >= $fv_likes_1))"
        ),
        params={"fv_type": "news", "fv_likes": 100, "fv_type_1": "blog", "fv_likes_1": 500},
    ),
    Case(
        "== None",
        filters={"field": "meta.num", "operator": "==", "value": None},
        cypher_query="doc.num IS NULL",
    ),
    Case(
        "!= None",
        filters={"field": "meta.num", "operator": "!=", "value": None},
        cypher_query="doc.num IS NOT NULL",
    ),
    Case(
        "nested_meta_key_is_quoted",
        filters={"field": "meta.a.b", "operator": "==", "value": 1},
        cypher_query="doc.`a.b` = $fv_a_b",
        params={"fv_a_b": 1},
    ),
    Case(
        "> iso_date",
        filters={"field": "meta.date", "operator": ">", "value": "1972-12-11T19:54:58"},
        cypher_query="doc.date > $fv_date",
        params={"fv_date": "1972-12-11T19:54:58"},
    ),
    Case(
        "> non_date_string",
        filters={"field": "meta.num", "operator": ">", "value": "1"},
        expectation=pytest.raises(FilterError),
    ),
    Case(
        "> list",
        filters={"field": "meta.num", "operator": ">", "value": [1]},
        expectation=pytest.raises(FilterError),
    ),
    Case(
        "NOT treats unknown as false",
        filters={
            "operator": "NOT",
            "conditions": [
                {"field": "num", "operator": "==", "value": 100},
                {"field": "name", "operator": "==", "value": "x"},
            ],
        },
        cypher_query="NOT (coalesce(doc.num = $fv_num, false) AND coalesce(doc.name = $fv_name, false))",
        params={"fv_num": 100, "fv_name": "x"},
    ),
    Case(
        "empty_filter",
        filters={},
        expectation=pytest.raises(Neo4jFilterParserError),
    ),
    Case(
        "unsupported_logical_operator",
        filters={
            "operator": "XOR",
            "conditions": [
                {"field": "type", "operator": "==", "value": "blog"},
                {"field": "likes", "operator": ">=", "value": 500},
            ],
        },
        expectation=pytest.raises(Neo4jFilterParserError),
    ),
    Case(
        "unsupported_comparison_operator",
        filters={
            "operator": "XOR",
            "conditions": [
                {"field": "type", "operator": "==", "value": "blog"},
                {"field": "likes", "operator": "mod", "value": 500},  # here
            ],
        },
        expectation=pytest.raises(Neo4jFilterParserError),
    ),
    Case(
        "empty_conditions",
        filters={"operator": "AND", "conditions": []},
        expectation=pytest.raises(Neo4jFilterParserError),
    ),
    Case(
        "wrong_conditions_type",
        filters={"operator": "AND", "conditions": 2},
        expectation=pytest.raises(Neo4jFilterParserError),
    ),
    Case(
        "no_logical_operator_provided",
        filters={"conditions": [{"field": "type", "operator": "==", "value": "blog"}]},
        expectation=pytest.raises(Neo4jFilterParserError),
    ),
    Case(
        "no_comparison_operator_provided",
        filters={"operator": "AND", "conditions": [{"field": "type", "value": "blog"}]},
        expectation=pytest.raises(Neo4jFilterParserError),
    ),
]


@pytest.mark.parametrize("filters,expected_cypher,expected_params,expectation", [tc.as_param() for tc in TEST_CASES])
def test_filter_converter(filters, expected_cypher, expected_params, expectation):
    parser = FilterParser()
    converter = Neo4jQueryConverter("doc")

    with expectation:
        filter_ast = parser.parse(filters)
        cypher_query, params = converter.convert(filter_ast)

        assert cypher_query == expected_cypher
        assert params == expected_params


def test_parser_errors_are_haystack_filter_errors():
    assert issubclass(Neo4jFilterParserError, FilterError)
