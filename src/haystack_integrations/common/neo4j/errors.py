# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""Errors raised by the Neo4j document store, client and filter parser."""

from haystack.document_stores.errors import DocumentStoreError
from haystack.errors import FilterError


class Neo4jDocumentStoreError(DocumentStoreError):
    """Error for issues that occur in a Neo4j Document Store."""


class Neo4jClientError(DocumentStoreError):
    """Error for issues that occur in a Neo4j client."""


class Neo4jFilterParserError(FilterError):
    """Raised when metadata filters fail to parse. A ``FilterError``, as Haystack's DocumentStore protocol expects."""
