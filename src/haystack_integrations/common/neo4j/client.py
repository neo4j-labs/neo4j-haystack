# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Thin wrapper around the Neo4j Python driver, shared by ``Neo4jDocumentStore`` and the Cypher components.

Ported from the community ``neo4j-haystack`` package (``neo4j_haystack.client``). Changes from the original:

- ``username`` / ``password`` are Haystack ``Secret``s (default: ``NEO4J_USERNAME`` / ``NEO4J_PASSWORD`` env vars), so
  ``to_dict()`` never writes a password. ``use_env`` is gone; Secrets cover it.
- ``database`` defaults to ``None`` (the server's default database).
- Vector indexes are created with ``CREATE VECTOR INDEX`` (works on Neo4j 5.13+ and 2025.x).
"""

import copy
import logging
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from haystack import default_from_dict, default_to_dict
from haystack.utils import Secret, deserialize_secrets_inplace
from neo4j import GraphDatabase, ManagedTransaction, Record, Result, ResultSummary, Session, unit_of_work

from haystack_integrations.common.neo4j.errors import Neo4jClientError
from haystack_integrations.common.neo4j.filters import AST, Neo4jQueryConverter

logger = logging.getLogger(__name__)

NODE_VAR = "doc"
"""Variable name used in generated Cypher for Document nodes, e.g. ``MATCH (doc:Document) RETURN doc``."""

DEFAULT_NEO4J_URI = "bolt://localhost:7687"

Neo4jRecord = dict[str, Any]
"""A data item returned from a Neo4j query."""

SimilarityFunction = Literal["cosine", "euclidean"]


def _secret_from_env(name: str) -> Callable[[], Secret]:
    return lambda: Secret.from_env_var(name, strict=False)


@dataclass
class VectorStoreIndexInfo:
    """A vector index as reported by ``SHOW INDEXES``."""

    index_name: str
    node_label: str
    property_key: str
    dimensions: int
    similarity_function: str


@dataclass
class Neo4jClientConfig:
    """
    How to connect to Neo4j: URL, database, credentials and optional driver/session/transaction settings.

    ```python
    from haystack.utils import Secret

    config = Neo4jClientConfig(
        url="bolt://localhost:7687",
        username=Secret.from_env_var("NEO4J_USERNAME"),
        password=Secret.from_env_var("NEO4J_PASSWORD"),
        database="neo4j",
        driver_config={"connection_timeout": 30},
        transaction_config={"timeout": 10},
    )
    ```

    :param url: Connection URI, see https://neo4j.com/docs/api/python-driver/current/api.html#uri
    :param database: Database name. ``None`` uses the server's default database.
    :param username: Username as a ``Secret``. Default: the ``NEO4J_USERNAME`` env var.
    :param password: Password as a ``Secret``. Default: the ``NEO4J_PASSWORD`` env var.
    :param driver_config: Extra keyword arguments for ``GraphDatabase.driver`` (e.g. ``connection_timeout``).
    :param session_config: Extra keyword arguments for ``driver.session`` (e.g. ``fetch_size``).
    :param transaction_config: ``timeout`` and/or ``metadata`` for every transaction.
    :param auth: A driver auth object (e.g. ``neo4j.bearer_auth(...)``) used instead of username/password. Not
        serialized by ``to_dict()``. ``driver_config["auth"]`` works too.
    """

    url: str = DEFAULT_NEO4J_URI
    database: str | None = None
    username: Secret | None = field(default_factory=_secret_from_env("NEO4J_USERNAME"))
    password: Secret | None = field(default_factory=_secret_from_env("NEO4J_PASSWORD"))

    driver_config: Mapping[str, Any] = field(default_factory=dict)
    session_config: Mapping[str, Any] = field(default_factory=dict)
    transaction_config: Mapping[str, Any] = field(default_factory=dict)

    auth: Any = field(default=None)

    def __post_init__(self) -> None:
        if not self.url:
            msg = "The `url` attribute is mandatory to connect to database."
            raise ValueError(msg)
        for name in ("username", "password"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Secret):
                msg = f"`{name}` must be a haystack Secret, e.g. Secret.from_env_var(...) or Secret.from_token(...)."
                raise TypeError(msg)

        self.auth = self.auth or self.driver_config.get("auth")
        # Keep "auth" out of driver_config so the driver does not get it twice.
        self.driver_config = {k: v for k, v in self.driver_config.items() if k != "auth"}

    def resolve_auth(self) -> Any:
        """The ``auth`` object if set, else ``(username, password)`` from the Secrets."""
        if self.auth is not None:
            return self.auth
        username = self.username.resolve_value() if self.username else None
        password = self.password.resolve_value() if self.password else None
        if username and password:
            return (username, password)
        msg = (
            "Neo4j credentials are missing. Set the NEO4J_USERNAME and NEO4J_PASSWORD environment variables, "
            "or pass `username`/`password` Secrets, `auth`, or `driver_config['auth']`."
        )
        raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary. Secrets are saved by reference (env var name), never by value."""
        return default_to_dict(
            self,
            url=self.url,
            database=self.database,
            username=self.username.to_dict() if self.username else None,
            password=self.password.to_dict() if self.password else None,
            driver_config=dict(self.driver_config),
            session_config=dict(self.session_config),
            transaction_config=dict(self.transaction_config),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Neo4jClientConfig":
        """Deserialize from a dictionary (``data`` is not modified)."""
        data = copy.deepcopy(data)
        deserialize_secrets_inplace(data["init_parameters"], keys=["username", "password"])
        return default_from_dict(cls, data)


class Neo4jClient:
    """
    Runs the Cypher queries used by ``Neo4jDocumentStore`` and the Cypher components, applying the settings from a
    ``Neo4jClientConfig``. The driver connects lazily, on the first query.
    """

    def __init__(self, config: Neo4jClientConfig):
        self._config = config
        self._driver = GraphDatabase.driver(config.url, auth=config.resolve_auth(), **config.driver_config)
        self._filter_converter = Neo4jQueryConverter(NODE_VAR)

    # ------------------------------------------------------------------ indexes

    def create_index(
        self,
        index_name: str,
        label: str,
        property_key: str,
        dimension: int,
        similarity_function: SimilarityFunction,
    ) -> None:
        """Create a vector index on ``label.property_key``. No-op if an index with this name already exists."""
        if similarity_function not in ("cosine", "euclidean"):
            msg = f"similarity_function must be 'cosine' or 'euclidean', got {similarity_function!r}."
            raise ValueError(msg)
        dimension = int(dimension)  # index OPTIONS take literals, so validate before inlining

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> None:
            tx.run(
                f"""
                CREATE VECTOR INDEX {_quote(index_name)} IF NOT EXISTS
                FOR ({NODE_VAR}:{_quote(label)}) ON {NODE_VAR}.{_quote(property_key)}
                OPTIONS {{indexConfig: {{
                    `vector.dimensions`: {dimension},
                    `vector.similarity_function`: '{similarity_function}'
                }}}}
                """
            )

        with self._begin_session() as session:
            session.execute_write(_mgt_tx)

    def retrieve_vector_index(self, index_name: str, node_label: str, property_key: str) -> VectorStoreIndexInfo | None:
        """
        Find the vector index named ``index_name``, or the one on ``node_label.property_key``.

        :raises Neo4jClientError: If more than one index matches.
        """

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> list[Record]:
            result = tx.run(
                """
                SHOW INDEXES YIELD name, type, labelsOrTypes, properties, options
                WHERE type = 'VECTOR' AND
                (name = $index_name OR (labelsOrTypes[0] = $node_label AND properties[0] = $property_key))
                RETURN name, labelsOrTypes, properties, options
                """,
                index_name=index_name,
                node_label=node_label,
                property_key=property_key,
            )
            return list(result)

        with self._begin_session() as session:
            found_indexes = session.execute_read(_mgt_tx)

        if len(found_indexes) > 1:
            msg = (
                "Failed to retrieve vector index from Neo4j. "
                "There were several indexes found with a given search criteria: "
                f"$index_name='{index_name}' OR ($node_label='{node_label}' AND $property_key='{property_key}'). "
                "Please make sure the Neo4jDocumentStore points to an unambiguous vector index"
            )
            raise Neo4jClientError(msg)

        return self._vector_store_index_info(found_indexes[0]) if found_indexes else None

    def create_index_if_missing(
        self,
        index_name: str,
        label: str,
        property_key: str,
        dimension: int,
        similarity_function: SimilarityFunction,
    ) -> None:
        """Create the vector index unless one with this name, or on this label+property, already exists."""
        if not self.retrieve_vector_index(index_name, label, property_key):
            logger.debug("Creating a new index(%s) as it is not present in the configured Neo4j database", index_name)
            self.create_index(index_name, label, property_key, dimension, similarity_function)

    def delete_index(self, index_name: str) -> None:
        """Drop the index ``index_name``. No error if it does not exist."""

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> None:
            tx.run(f"DROP INDEX {_quote(index_name)} IF EXISTS")

        with self._begin_session() as session:
            session.execute_write(_mgt_tx)

    # ------------------------------------------------------------------ nodes

    def delete_nodes(self, node_label: str, filter_ast: AST | None = None) -> None:
        """``DETACH DELETE`` the nodes with ``node_label`` that match the filters (all of them if no filters)."""

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> None:
            where_clause, where_params = self._where_clause(filter_ast)
            tx.run(
                f"MATCH ({NODE_VAR}:{_quote(node_label)}) {where_clause} DETACH DELETE {NODE_VAR}",
                parameters=where_params,
            )

        with self._begin_session() as session:
            session.execute_write(_mgt_tx)

    def update_embedding(self, node_label: str, embedding_field: str, records: list[dict[str, Any]]) -> None:
        """
        Set the embedding of existing nodes with ``db.create.setNodeVectorProperty``.

        :param records: ``[{"id": "doc_id1", "embedding": [0.8, 0.9, ...]}, ...]``
        """

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> None:
            tx.run(
                f"""
                UNWIND $records AS row
                MATCH ({NODE_VAR}:{_quote(node_label)} {{id: row.id}})
                CALL db.create.setNodeVectorProperty({NODE_VAR}, $embedding_field, row.embedding)
                """,
                records=records,
                embedding_field=embedding_field,
            )

        with self._begin_session() as session:
            session.execute_write(_mgt_tx)

    def merge_nodes(self, node_label: str, embedding_field: str, records: list[Neo4jRecord]) -> ResultSummary:
        """
        Create or update one node per record, matched by ``id``. All record keys become node properties; the
        embedding (``records[i][embedding_field]``, if not null) is set with ``db.create.setNodeVectorProperty``.
        """

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> ResultSummary:
            field = _quote(embedding_field)
            result = tx.run(
                f"""
                UNWIND $records AS row
                MERGE ({NODE_VAR}:{_quote(node_label)} {{id: row.id}})
                SET {NODE_VAR} += row{{.*, {field}: null}}
                WITH {NODE_VAR}, row
                WHERE row.{field} IS NOT NULL
                CALL db.create.setNodeVectorProperty({NODE_VAR}, $embedding_field, row.{field})
                """,
                records=records,
                embedding_field=embedding_field,
            )
            return result.consume()

        with self._begin_session() as session:
            return session.execute_write(_mgt_tx)

    def count_nodes(self, node_label: str, filter_ast: AST | None = None) -> int:
        """Count nodes with ``node_label`` matching the filters."""

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> int:
            where_clause, where_params = self._where_clause(filter_ast)
            result = tx.run(
                f"MATCH ({NODE_VAR}:{_quote(node_label)}) {where_clause} RETURN count(*) AS count",
                parameters=where_params,
            )
            return result.single(strict=True).value()

        with self._begin_session() as session:
            return session.execute_read(_mgt_tx)

    def find_nodes(
        self,
        node_label: str,
        filter_ast: AST | None = None,
        skip_properties: list[str] | None = None,
        fetch_size: int = 1000,
    ) -> Generator[Neo4jRecord, None, None]:
        """
        Yield the properties of nodes with ``node_label`` matching the filters.

        :param skip_properties: Properties to leave out, e.g. ``["embedding"]``.
        :param fetch_size: How many records the driver fetches per round trip.
        """
        where_clause, where_params = self._where_clause(filter_ast)
        query = (
            f"MATCH ({NODE_VAR}:{_quote(node_label)}) {where_clause} "
            f"RETURN {NODE_VAR}{self._map_projection(skip_properties)}"
        )
        for record in self.query_nodes(query=query, parameters=where_params, fetch_size=fetch_size):
            yield cast(Neo4jRecord, record.data().get(NODE_VAR))

    def update_node(self, node_label: str, doc_id: str, data: dict[str, Any]) -> Neo4jRecord | None:
        """Merge ``data`` into the properties of the node with ``id = doc_id``. Returns the node, or ``None``."""

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> Record | None:
            result = tx.run(
                f"MATCH ({NODE_VAR}:{_quote(node_label)} {{id: $doc_id}}) "
                f"SET {NODE_VAR} += $doc_data RETURN {NODE_VAR}",
                doc_id=doc_id,
                doc_data=data,
            )
            return result.single(strict=False)

        with self._begin_session() as session:
            record = session.execute_write(_mgt_tx)

        return record.data().get(NODE_VAR) if record else None

    # ------------------------------------------------------------------ queries

    def query_nodes(
        self, query: str, parameters: dict[str, Any] | None = None, fetch_size: int = 1000
    ) -> Generator[Record, None, None]:
        """
        Run a read query and yield records as they arrive (the driver buffers ``fetch_size`` at a time).

        The transaction stays open while you iterate, so keep ``transaction_config["timeout"]`` in mind.
        """
        with self._begin_session(fetch_size=fetch_size) as session:
            with session.begin_transaction(
                metadata=self._config.transaction_config.get("metadata"),
                timeout=self._config.transaction_config.get("timeout"),
            ) as tx:
                result: Result = tx.run(query, parameters=parameters)
                yield from result

    def query_embeddings(  # noqa: PLR0913, PLR0917
        self,
        index: str,
        top_k: int,
        embedding: list[float],
        filter_ast: AST | None = None,
        skip_properties: list[str] | None = None,
        vector_top_k: int | None = None,
    ) -> list[Neo4jRecord]:
        """
        Vector search on ``index``, then filter the hits with ``WHERE`` and return the best ``top_k``.

        Filters run *after* the vector search. Set ``vector_top_k`` > ``top_k`` to fetch more candidates so enough
        remain after filtering.
        """
        if vector_top_k and vector_top_k < top_k:
            logger.warning(
                "Make sure 'vector_top_k'(=%s) is greater than 'top_k'(=%s) parameter. Using 'top_k' instead",
                vector_top_k,
                top_k,
            )
            vector_top_k = top_k

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> list[Record]:
            where_clause, where_params = self._where_clause(filter_ast)
            result = tx.run(
                f"""
                CALL db.index.vector.queryNodes($index, $vector_top_k, $embedding)
                YIELD node AS {NODE_VAR}, score
                WITH {NODE_VAR}, score {where_clause}
                RETURN {NODE_VAR}{self._map_projection(skip_properties)}, score
                ORDER BY score DESC LIMIT $top_k
                """,
                parameters={
                    "index": index,
                    "top_k": top_k,
                    "embedding": embedding,
                    "vector_top_k": vector_top_k or top_k,
                    **where_params,
                },
            )
            return list(result)

        with self._begin_session() as session:
            records = session.execute_read(_mgt_tx)

        return [{**record.value(NODE_VAR), "score": record.value("score")} for record in records]

    def execute_write(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> tuple[ResultSummary, list[dict[str, Any]]]:
        """Run any write query. Returns ``(summary, records)``."""

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> tuple[ResultSummary, list[dict[str, Any]]]:
            result = tx.run(query, parameters=parameters)
            records = result.data()
            return result.consume(), records

        with self._begin_session() as session:
            return session.execute_write(_mgt_tx)

    def execute_read(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> tuple[ResultSummary, list[dict[str, Any]]]:
        """Run any read query. Returns ``(summary, records)``."""

        @self._unit_of_work()
        def _mgt_tx(tx: ManagedTransaction) -> tuple[ResultSummary, list[dict[str, Any]]]:
            result = tx.run(query, parameters=parameters)
            records = result.data()
            return result.consume(), records

        with self._begin_session() as session:
            return session.execute_read(_mgt_tx)

    # ------------------------------------------------------------------ lifecycle

    def verify_connectivity(self) -> None:
        """:raises Neo4jClientError: If the database can't be reached with the configured URL and credentials."""
        try:
            self._driver.verify_connectivity()
        except Exception as err:
            msg = "Could not connect to Neo4j database. Please ensure that the url and provided credentials are correct"
            raise Neo4jClientError(msg) from err

    def close_driver(self) -> None:
        logger.debug("Closing driver instance created for Neo4j client to release its connection pool")
        self._driver.close()

    def _begin_session(self, **session_kwargs: Any) -> Session:
        session_config = {**self._config.session_config, **session_kwargs}
        return self._driver.session(database=self._config.database, **session_config)

    def _unit_of_work(self) -> Callable:
        """``neo4j.unit_of_work`` with the configured transaction ``metadata`` and ``timeout``."""
        return unit_of_work(
            metadata=self._config.transaction_config.get("metadata"),
            timeout=self._config.transaction_config.get("timeout"),
        )

    def _where_clause(self, filter_ast: AST | None) -> tuple[str, dict[str, Any]]:
        """``("WHERE <expr>", params)`` for the filters, or ``("", {})`` without filters."""
        if filter_ast:
            query, params = self._filter_converter.convert(filter_ast)
            return f"WHERE {query}", params
        return "", {}

    def _map_projection(self, skip_properties: list[str] | None) -> str:
        """Map projection returning all properties except ``skip_properties``, e.g. ``{.*, `embedding`: null}``."""
        all_props = [".*"] + [f"{_quote(p)}: null" for p in skip_properties or []]
        return "{" + ", ".join(all_props) + "}"

    def _vector_store_index_info(self, record: Record) -> VectorStoreIndexInfo:
        return VectorStoreIndexInfo(
            index_name=record["name"],
            node_label=record["labelsOrTypes"][0],
            property_key=record["properties"][0],
            dimensions=record["options"]["indexConfig"]["vector.dimensions"],
            similarity_function=record["options"]["indexConfig"]["vector.similarity_function"],
        )


def _quote(name: str) -> str:
    """Backtick-quote a label, property or index name for safe use in Cypher."""
    return "`" + name.replace("`", "``") + "`"
