# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Convert Cypher query parameters into values the Neo4j driver accepts.

The driver takes plain values, lists and dicts, but not dataclasses. ``Neo4jQueryParametersMarshaller`` walks the
parameters and converts ``Document``, ``ChatMessage`` and other dataclasses to dicts, so a query can use
``$document.content`` or ``$messages[0].role``. Pass your own marshaller to the reader/writer for other types.

Ported from the community ``neo4j-haystack`` package (``neo4j_haystack.serialization``).
"""

from dataclasses import asdict, is_dataclass
from typing import Any, Protocol

from haystack import Document
from haystack.dataclasses import ChatMessage


class QueryParametersMarshaller(Protocol):
    """Converts a query parameter value into a type the Neo4j driver accepts."""

    def supports(self, obj: Any) -> bool: ...

    def marshal(self, obj: Any) -> Any: ...


class DocumentQueryParametersMarshaller:
    """``Document`` -> flat dict (``Document.to_dict(flatten=True)``: meta keys at the top level)."""

    def supports(self, obj: Any) -> bool:
        return isinstance(obj, Document)

    def marshal(self, obj: Any) -> dict[str, Any]:
        return obj.to_dict(flatten=True)


class ChatMessageParametersMarshaller:
    """``ChatMessage`` -> dict (``ChatMessage.to_dict()``)."""

    def supports(self, obj: Any) -> bool:
        return isinstance(obj, ChatMessage)

    def marshal(self, obj: Any) -> dict[str, Any]:
        return obj.to_dict()


class DataclassQueryParametersMarshaller:
    """Any dataclass instance -> dict (``dataclasses.asdict``)."""

    def supports(self, obj: Any) -> bool:
        return is_dataclass(obj) and not isinstance(obj, type)

    def marshal(self, obj: Any) -> dict[str, Any]:
        return asdict(obj)


class Neo4jQueryParametersMarshaller:
    """
    Default marshaller: walks dicts and lists and converts the values the other marshallers support.

    ```python
    @dataclass
    class YearInfo:
        year: int = 2024

    Neo4jQueryParametersMarshaller().marshal({"year_info": YearInfo()})  # {"year_info": {"year": 2024}}
    ```
    """

    def __init__(self) -> None:
        # The first marshaller that supports a value is used.
        self._marshallers: list[QueryParametersMarshaller] = [
            DocumentQueryParametersMarshaller(),
            ChatMessageParametersMarshaller(),
            DataclassQueryParametersMarshaller(),
        ]

    def supports(self, _obj: Any) -> bool:
        return True

    def marshal(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {key: self.marshal(value) for key, value in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [self.marshal(value) for value in obj]

        marshaller = next((m for m in self._marshallers if m.supports(obj)), None)
        return self.marshal(marshaller.marshal(obj)) if marshaller else obj
