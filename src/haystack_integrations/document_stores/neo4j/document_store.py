# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
``Neo4jDocumentStore``: stores Haystack Documents as Neo4j nodes and searches them with a Neo4j vector index.

Ported from the community ``neo4j-haystack`` package (``neo4j_haystack.document_stores``).
"""

import copy
import logging
import numbers
from collections.abc import Generator, Iterable, MutableMapping
from itertools import islice
from typing import Any, ClassVar

from haystack import Document, default_from_dict, default_to_dict
from haystack.document_stores.errors import DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from tqdm import tqdm

from haystack_integrations.common.neo4j.client import (
    DEFAULT_NEO4J_URI,
    Neo4jClient,
    Neo4jClientConfig,
    Neo4jRecord,
    SimilarityFunction,
)
from haystack_integrations.common.neo4j.filters import COMPARISON_OPS, FilterParser, OperatorAST
from haystack_integrations.common.neo4j.serialization import QueryParametersMarshaller

logger = logging.getLogger(__name__)

FilterType = dict[str, Any]


class Neo4jDocumentStore:
    """
    Document store for [Neo4j](https://neo4j.com/) with dense retrieval through a
    [vector index](https://neo4j.com/docs/cypher-manual/current/indexes/semantic-indexes/vector-indexes/).

    Each Document is one node (label ``node_label``, default ``Document``). ``id``, ``content``, the embedding and
    every ``meta`` key are node properties at the same level:

    ```json
    {"id": "793764", "content": "Aliens and UFOs...", "embedding": [...], "title": "Alien Chronicles", "runtime": 70.0}
    ```

    Nested meta dicts are flattened (``{"a": {"b": 1}}`` is stored as property ``a.b``). Number lists that mix ints
    and floats are stored as floats. Other lists of mixed or non-primitive values can't be node properties and are
    skipped with a warning.

    Filters use Haystack's filter syntax; ``meta.<key>`` and ``<key>`` both refer to the node property ``<key>``.
    Vector search runs first and filters are applied to its results (use ``expand_top_k`` to fetch more candidates).
    Requires Neo4j 5.13 or later.

    ```python
    from haystack.utils import Secret
    from haystack_integrations.document_stores.neo4j import Neo4jDocumentStore

    document_store = Neo4jDocumentStore(
        url="bolt://localhost:7687",
        username=Secret.from_env_var("NEO4J_USERNAME"),
        password=Secret.from_env_var("NEO4J_PASSWORD"),
        database="neo4j",
        embedding_dim=384,
        index="document-embeddings",  # vector index name
        node_label="Document",
    )
    document_store.write_documents(documents)
    ```
    """

    SIMILARITY_MAP: ClassVar[dict[str, SimilarityFunction]] = {"cosine": "cosine", "l2": "euclidean"}

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        url: str = DEFAULT_NEO4J_URI,
        database: str | None = None,
        username: Secret | None = Secret.from_env_var("NEO4J_USERNAME", strict=False),  # noqa: B008
        password: Secret | None = Secret.from_env_var("NEO4J_PASSWORD", strict=False),  # noqa: B008
        client_config: Neo4jClientConfig | None = None,
        index: str = "document-embeddings",
        node_label: str = "Document",
        embedding_dim: int = 768,
        embedding_field: str = "embedding",
        similarity: str = "cosine",
        progress_bar: bool = False,
        create_index_if_missing: bool = True,
        recreate_index: bool = False,
        write_batch_size: int = 100,
        verify_connectivity: bool = True,
        document_marshaller: QueryParametersMarshaller | None = None,
        neo4j_client: Neo4jClient | None = None,
    ):
        """
        Create the store. Connects to Neo4j right away (verifies the connection and creates the index by default).

        :param url: Neo4j connection URI. Ignored when ``client_config`` is given.
        :param database: Database name; ``None`` uses the server default. Ignored when ``client_config`` is given.
        :param username: Username Secret (default: ``NEO4J_USERNAME`` env var). Ignored when ``client_config`` is given.
        :param password: Password Secret (default: ``NEO4J_PASSWORD`` env var). Ignored when ``client_config`` is given.
        :param client_config: Full connection settings (driver/session/transaction options). See ``Neo4jClientConfig``.
        :param index: Name of the vector index used to store and query embeddings.
        :param node_label: Label of the nodes that hold Documents.
        :param embedding_dim: Embedding dimension of the vector index.
        :param embedding_field: Node property that holds the embedding.
        :param similarity: ``"cosine"`` or ``"l2"``.
        :param progress_bar: Show a tqdm progress bar when writing.
        :param create_index_if_missing: Create the vector index if it doesn't exist. Ignored if ``recreate_index``.
        :param recreate_index: Drop the index **and delete all nodes with** ``node_label``, then create the index.
        :param write_batch_size: Documents written per transaction.
        :param verify_connectivity: Check the connection and credentials on creation.
        :param document_marshaller: Custom ``Document`` -> node properties conversion. Rarely needed.
        :param neo4j_client: A ready ``Neo4jClient`` to use instead of creating one (mainly for tests).
        :raises ValueError: If ``similarity`` isn't supported.
        """
        self.index = index
        self.node_label = node_label
        self.embedding_dim = embedding_dim
        self.embedding_field = embedding_field
        self.similarity = similarity
        self.similarity_function = self._get_distance(similarity)
        self.progress_bar = progress_bar
        self.create_index_if_missing = create_index_if_missing
        self.recreate_index = recreate_index
        self.write_batch_size = write_batch_size
        self.verify_connectivity = verify_connectivity

        self.document_marshaller = document_marshaller or _DefaultDocumentMarshaller()
        self.filter_parser = FilterParser()

        if neo4j_client:
            self.neo4j_client = neo4j_client
            self.client_config = neo4j_client._config
        else:
            self.client_config = client_config or Neo4jClientConfig(
                url=url, database=database, username=username, password=password
            )
            self.neo4j_client = Neo4jClient(self.client_config)

        if verify_connectivity:
            self.neo4j_client.verify_connectivity()

        if recreate_index:
            self.delete_index()
            self.create_index()
        elif create_index_if_missing:
            self.neo4j_client.create_index_if_missing(
                self.index, self.node_label, self.embedding_field, self.embedding_dim, self.similarity_function
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the store. Connection settings are saved under ``client_config``; Secrets by reference only."""
        data = default_to_dict(
            self,
            index=self.index,
            node_label=self.node_label,
            embedding_dim=self.embedding_dim,
            embedding_field=self.embedding_field,
            similarity=self.similarity,
            progress_bar=self.progress_bar,
            create_index_if_missing=self.create_index_if_missing,
            recreate_index=self.recreate_index,
            write_batch_size=self.write_batch_size,
            verify_connectivity=self.verify_connectivity,
        )
        data["init_parameters"]["client_config"] = self.client_config.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Neo4jDocumentStore":
        """Deserialize the store (``data`` is not modified)."""
        data = copy.deepcopy(data)
        client_config = data["init_parameters"].get("client_config")
        if isinstance(client_config, dict):
            data["init_parameters"]["client_config"] = Neo4jClientConfig.from_dict(client_config)
        return default_from_dict(cls, data)

    # ------------------------------------------------------------------ DocumentStore protocol

    def count_documents(self) -> int:
        """Number of stored documents."""
        return self.count_documents_with_filter()

    def filter_documents(self, filters: FilterType | None = None) -> list[Document]:
        """
        Documents matching ``filters`` (all documents without filters), with embeddings.

        See https://docs.haystack.deepset.ai/docs/metadata-filtering for the filter syntax.
        """
        return list(self.get_all_documents_generator(filters, return_embedding=True))

    def write_documents(self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE) -> int:
        """
        Write documents. Documents with embeddings are indexed right away; add embeddings later with
        ``update_embeddings``.

        :param policy: ``SKIP`` keeps existing documents, ``FAIL`` raises if any id exists, ``OVERWRITE`` and
            ``NONE`` replace existing documents with the same id.
        :raises DuplicateDocumentError: With ``FAIL`` when a document id already exists.
        :raises ValueError: If ``documents`` contains something other than ``Document``.
        :returns: Number of documents written.
        """
        for doc in documents:
            if not isinstance(doc, Document):
                msg = f"DocumentStore.write_documents() expects a list of Documents but got an element of {type(doc)}."
                raise ValueError(msg)

        if not documents:
            logger.warning("Calling Neo4jDocumentStore.write_documents() with an empty list")
            return 0

        documents_to_write = self._handle_duplicate_documents(documents, policy)

        documents_written = 0
        with tqdm(
            total=len(documents_to_write),
            desc=f"Write Documents<index: {self.index},node_label: {self.node_label}>",
            unit=" docs",
            disable=not self.progress_bar,
        ) as progress_bar:
            for document_batch in _batches(documents_to_write, self.write_batch_size):
                records = [self._document_to_neo4j_record(doc) for doc in document_batch]
                self.neo4j_client.merge_nodes(self.node_label, self.embedding_field, records)
                documents_written += len(records)
                progress_bar.update(len(records))

        return documents_written

    def delete_documents(self, document_ids: list[str]) -> None:
        """Delete the documents with these ids. Ids that don't exist are ignored."""
        self.delete_all_documents(document_ids)

    # ------------------------------------------------------------------ extras

    def update_embeddings(self, documents: list[Document], batch_size: int = 100) -> None:
        """Set the embeddings of already stored documents (matched by id), e.g. after changing the embedder."""
        logger.debug("Updating embeddings for %s docs...", len(documents))

        with tqdm(
            total=len(documents), disable=not self.progress_bar, unit=" docs", desc="Updating embeddings"
        ) as progress_bar:
            for document_batch in _batches(documents, batch_size):
                only_embeddings = [
                    {"id": doc.id, "embedding": [float(v) for v in doc.embedding]} for doc in document_batch
                ]
                self.neo4j_client.update_embedding(self.node_label, self.embedding_field, only_embeddings)
                progress_bar.update(len(document_batch))

    def get_all_documents_generator(
        self,
        filters: FilterType | None = None,
        return_embedding: bool | None = None,
        batch_size: int = 1000,
    ) -> Generator[Document, None, None]:
        """
        Yield documents matching ``filters`` without loading them all into memory.

        :param return_embedding: Include embeddings (off by default, they are large).
        :param batch_size: Records the driver fetches per round trip.
        """
        filter_ast = self._parse_filters(filters=filters)
        skip_properties = [] if return_embedding else [self.embedding_field]
        records = self.neo4j_client.find_nodes(self.node_label, filter_ast, skip_properties, fetch_size=batch_size)
        return (self._neo4j_record_to_document(rec) for rec in records)

    def get_document_by_id(self, document_id: str) -> Document | None:
        """The document with ``document_id``, or ``None``."""
        records = self.get_documents_by_id([document_id])
        if len(records) > 1:
            logger.warning(
                "get_document_by_id: Found more than one document for a given id(`%s`). "
                "Expected: 1, Found: %s. Please make sure your data has unique ids",
                document_id,
                len(records),
            )
        return records[0] if records else None

    def get_documents_by_id(self, document_ids: list[str], batch_size: int = 1_000) -> list[Document]:
        """The documents with these ids, looked up ``batch_size`` ids at a time."""
        documents: list[Document] = []
        for batch_ids in _batches(document_ids, batch_size):
            filter_ast = self.filter_parser.comparison_op("id", COMPARISON_OPS.OP_IN, list(batch_ids))
            records = self.neo4j_client.find_nodes(self.node_label, filter_ast)
            documents.extend(self._neo4j_record_to_document(rec) for rec in records)
        return documents

    def count_documents_with_filter(self, filters: FilterType | None = None) -> int:
        """Number of documents matching ``filters``."""
        return self.neo4j_client.count_nodes(self.node_label, self._parse_filters(filters=filters))

    def query_by_embedding(  # noqa: PLR0913, PLR0917
        self,
        query_embedding: list[float],
        filters: FilterType | None = None,
        top_k: int = 10,
        return_embedding: bool | None = None,
        scale_score: bool = True,
        expand_top_k: int | None = None,
    ) -> list[Document]:
        """
        The ``top_k`` documents most similar to ``query_embedding``.

        :param filters: Applied to the vector search results (Neo4j 5 vector indexes can't filter during the
            search), so more candidates are fetched first: see ``expand_top_k``.
        :param return_embedding: Include embeddings in the result.
        :param scale_score: ``True``: Neo4j's score in [0, 1] (1 = most similar; for cosine it is
            ``(1 + cosine) / 2``). ``False``: for cosine, the raw cosine similarity in [-1, 1]; for l2, unchanged.
        :param expand_top_k: Fetch this many candidates from the index before filtering, then keep the best ``top_k``
            that match. Default with filters: ``max(10 * top_k, 100)``; without filters: ``top_k``. Raise it if
            filtered searches return fewer than ``top_k`` documents.
        """
        if filters and expand_top_k is None:
            # Otherwise only the top_k nearest nodes are filtered, and a selective filter leaves nothing.
            expand_top_k = max(10 * top_k, 100)
        filter_ast = self._parse_filters(filters=filters)
        skip_properties = [] if return_embedding else [self.embedding_field]

        records = self.neo4j_client.query_embeddings(
            self.index, top_k, query_embedding, filter_ast, skip_properties, expand_top_k
        )
        if not scale_score and self.similarity == "cosine":
            # Neo4j reports cosine as (1 + cos) / 2; undo that to get the raw similarity.
            records = [{**rec, "score": 2 * rec["score"] - 1} for rec in records]
        return [self._neo4j_record_to_document(rec) for rec in records]

    def delete_all_documents(self, document_ids: list[str] | None = None, filters: FilterType | None = None) -> None:
        """
        Delete documents: all of them, or only those matching ``document_ids`` and/or ``filters`` (both must match).
        """
        filter_ast = self._parse_filters(ids=document_ids, filters=filters)
        self.neo4j_client.delete_nodes(self.node_label, filter_ast)

    def delete_index(self) -> None:
        """Drop the vector index **and delete all nodes with** ``node_label``."""
        self.neo4j_client.delete_index(self.index)
        self.delete_all_documents()

    def create_index(self) -> None:
        """Create the vector index (no-op if an index with this name exists)."""
        self.neo4j_client.create_index(
            self.index, self.node_label, self.embedding_field, self.embedding_dim, self.similarity_function
        )

    def update_document_meta(self, document_id: str, meta: dict[str, Any]) -> None:
        """
        Merge ``meta`` into the stored properties of a document (``SET doc += meta``). Existing keys not in ``meta``
        are kept.
        """
        if not self.neo4j_client.update_node(self.node_label, document_id, meta):
            logger.warning(
                "update_document_meta: Could not find document with id(%s) to update its meta attributes. "
                "Please check if provided id is valid",
                document_id,
            )

    # ------------------------------------------------------------------ helpers

    def _handle_duplicate_documents(self, documents: list[Document], policy: DuplicatePolicy) -> list[Document]:
        """With ``SKIP`` / ``FAIL``: drop in-batch duplicates and documents that already exist (or raise)."""
        if policy not in (DuplicatePolicy.SKIP, DuplicatePolicy.FAIL):
            return documents

        documents = self._drop_duplicate_documents(documents)
        existing_ids = {doc.id for doc in self.get_documents_by_id([doc.id for doc in documents])}

        if existing_ids and policy == DuplicatePolicy.FAIL:
            msg = f"Document with ids '{', '.join(sorted(existing_ids))}' already exists in index = '{self.index}'."
            raise DuplicateDocumentError(msg)

        return [doc for doc in documents if doc.id not in existing_ids]

    def _drop_duplicate_documents(self, documents: list[Document]) -> list[Document]:
        seen: set[str] = set()
        unique: list[Document] = []
        for document in documents:
            if document.id in seen:
                logger.info(
                    "Duplicate Documents: Document with id '%s' already exists in index '%s'", document.id, self.index
                )
                continue
            unique.append(document)
            seen.add(document.id)
        return unique

    def _get_distance(self, similarity: str) -> SimilarityFunction:
        try:
            return self.SIMILARITY_MAP[similarity]
        except KeyError as exc:
            msg = (
                f"Provided similarity '{similarity}' is not supported by Neo4jDocumentStore. "
                f"Please choose one of the options: {', '.join(self.SIMILARITY_MAP.keys())}"
            )
            raise ValueError(msg) from exc

    def _parse_filters(self, *, ids: list[str] | None = None, filters: FilterType | None = None) -> OperatorAST | None:
        """One syntax tree for ``ids`` (as ``id in [...]``) AND ``filters``; ``None`` if neither is given."""
        ids_ast = self.filter_parser.comparison_op("id", COMPARISON_OPS.OP_IN, ids) if ids else None
        filter_ast = self.filter_parser.parse(filters) if filters else None
        return self.filter_parser.combine(ids_ast, filter_ast)

    def _neo4j_record_to_document(self, record: Neo4jRecord) -> Document:
        if self.embedding_field != "embedding" and self.embedding_field in record:
            record = dict(record)
            record["embedding"] = record.pop(self.embedding_field)
        return Document.from_dict(record)

    def _document_to_neo4j_record(self, document: Document) -> Neo4jRecord:
        """Node properties for ``document``. Meta keys sit next to ``id``/``content``, so they must not clash."""
        record = self.document_marshaller.marshal(document)
        if self.embedding_field != "embedding" and "embedding" in record:
            record[self.embedding_field] = record.pop("embedding")
        return record

    def __del__(self) -> None:
        client = getattr(self, "neo4j_client", None)
        if client is not None:
            client.close_driver()


class _DefaultDocumentMarshaller:
    """
    ``Document`` -> node properties: ``Document.to_dict(flatten=True)``, then nested dicts flattened with ``.``
    (Neo4j properties can't be maps). Lists of non-primitive or mixed-type values are dropped, with one warning per
    property name (e.g. ``_split_overlap`` from ``DocumentSplitter``), not one per document.
    """

    def __init__(self, property_separator: str = "."):
        self.property_separator = property_separator
        self._warned: set[str] = set()

    def supports(self, document: Any) -> bool:
        return isinstance(document, Document)

    def marshal(self, document: Document) -> dict[str, Any]:
        doc_object = _flatten_dict(document.to_dict(flatten=True), separator=self.property_separator)
        return self._exclude_non_serializable_objects(doc_object)

    def _exclude_non_serializable_objects(self, doc_object: dict[str, Any]) -> dict[str, Any]:
        for prop_name in list(doc_object.keys()):
            value_seq = doc_object[prop_name]
            if not isinstance(value_seq, (list, set, tuple)) or len(value_seq) == 0:
                continue
            if _is_number_list(value_seq) and not all(isinstance(v, int) for v in value_seq):
                # Neo4j lists must hold one type: [1.0, 0, 0.5] (or numpy floats) is stored as floats.
                doc_object[prop_name] = [float(v) for v in value_seq]
                continue
            first_value = next(iter(value_seq))
            is_simple = self._is_simple_neo4j_type(first_value)
            is_homogeneous = is_simple and all(isinstance(value, type(first_value)) for value in value_seq)
            if not is_homogeneous:
                doc_object.pop(prop_name)
                if prop_name not in self._warned:
                    self._warned.add(prop_name)
                    logger.warning(
                        "Neo4j can't store lists of mixed or nested values: meta `%s` is not stored "
                        "(warned once per property).",
                        prop_name,
                    )
        return doc_object

    def _is_simple_neo4j_type(self, obj: Any) -> bool:
        return isinstance(obj, (bool, str, int, float, type(None), bytes))


def _is_number_list(values: Iterable) -> bool:
    return all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in values)


def _flatten_dict(dictionary: MutableMapping, parent_key: str = "", separator: str = ".") -> dict[str, Any]:
    items: list[tuple[str, Any]] = []
    for key, value in dictionary.items():
        new_key = f"{parent_key}{separator}{key}" if parent_key else key
        if isinstance(value, MutableMapping):
            items.extend(_flatten_dict(value, new_key, separator=separator).items())
        else:
            items.append((new_key, value))
    return dict(items)


def _batches(iterable: Iterable, n: int) -> Generator[tuple, None, None]:
    """Split ``iterable`` into tuples of up to ``n`` items."""
    it = iter(iterable)
    while batch := tuple(islice(it, n)):
        yield batch
