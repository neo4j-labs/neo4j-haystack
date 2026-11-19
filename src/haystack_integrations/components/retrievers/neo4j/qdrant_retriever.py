"""Haystack retriever that searches Qdrant and returns the matching Neo4j nodes, via neo4j-graphrag."""

from __future__ import annotations

import copy
import logging
from typing import Any

import neo4j
from haystack import Document, component, default_from_dict, default_to_dict
from haystack.core.serialization import component_to_dict
from haystack.lazy_imports import LazyImport
from haystack.utils import Secret, deserialize_component_inplace, deserialize_secrets_inplace

from haystack_integrations.common.neo4j.utils import patch_cypher_version
from haystack_integrations.components.retrievers.neo4j.graphrag_retriever import record_to_document

_INSTALL_HINT = "Run 'pip install \"haystack-neo4j[qdrant]\"' to use Neo4jQdrantRetriever"

with LazyImport(message=_INSTALL_HINT) as qdrant_import:
    from neo4j_graphrag.retrievers import QdrantNeo4jRetriever
    from neo4j_graphrag.types import RetrieverResultItem
    from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)

_DOCUMENT_KEY = "__haystack_document__"


@component
class Neo4jQdrantRetriever:
    """
    Vector search in **Qdrant**, then the matching nodes (and optionally their graph context) from **Neo4j**.

    Wraps neo4j-graphrag's ``QdrantNeo4jRetriever``: embeddings live in a Qdrant collection, each point's payload
    holds the id of a Neo4j node (``id_property_external``), and the node is looked up by its
    ``id_property_neo4j`` property. With ``retrieval_query`` you can traverse the graph from each matched ``node``.

    ```python
    from haystack_integrations.components.retrievers.neo4j import Neo4jQdrantRetriever

    retriever = Neo4jQdrantRetriever(
        url="bolt://localhost:7687",          # Neo4j; credentials from NEO4J_USERNAME / NEO4J_PASSWORD
        qdrant_url="http://localhost:6333",   # API key (if any) from QDRANT_API_KEY
        collection_name="chunks",
        id_property_external="neo4j_id",      # Qdrant payload field with the node id
        id_property_neo4j="id",               # Neo4j node property it matches
        node_label="Chunk",
        retrieval_query='''
            MATCH (node)<-[:HAS_CHUNK]-(article:Article)
            RETURN node.text AS text, article.title AS title, score
        ''',
        text_embedder=my_haystack_text_embedder,
    )
    documents = retriever.run(query="Which companies are investing in AI?")["documents"]
    ```
    """

    def __init__(  # noqa: PLR0913, PLR0915
        self,
        *,
        url: str,
        collection_name: str,
        id_property_neo4j: str,
        id_property_external: str = "id",
        username: Secret = Secret.from_env_var("NEO4J_USERNAME"),  # noqa: B008
        password: Secret = Secret.from_env_var("NEO4J_PASSWORD"),  # noqa: B008
        database: str | None = None,
        qdrant_url: str | None = None,
        qdrant_path: str | None = None,
        qdrant_api_key: Secret | None = Secret.from_env_var("QDRANT_API_KEY", strict=False),  # noqa: B008
        using: str | None = None,
        node_label: str | None = None,
        retrieval_query: str | None = None,
        return_properties: list[str] | None = None,
        text_field: str = "text",
        text_embedder: Any | None = None,
        top_k: int = 5,
        cypher_version: str | None = None,
    ) -> None:
        """
        Create a Neo4jQdrantRetriever. No network connection is made until ``warm_up()``.

        :param url: Neo4j connection URL, e.g. ``"bolt://localhost:7687"``.
        :param collection_name: Qdrant collection to search.
        :param id_property_neo4j: Neo4j node property that holds the id stored in Qdrant.
        :param id_property_external: Qdrant payload field with the Neo4j node id. If a point has no such field, its
            point id is used.
        :param username: Neo4j username as a ``Secret``.
        :param password: Neo4j password as a ``Secret``.
        :param database: Neo4j database name. Uses the server default if ``None``.
        :param qdrant_url: Qdrant server URL (e.g. ``"http://localhost:6333"``), or ``":memory:"``.
        :param qdrant_path: Path of a local, on-disk Qdrant instead of a server. Give this or ``qdrant_url``.
        :param qdrant_api_key: Qdrant API key as a ``Secret``. Default: ``QDRANT_API_KEY`` env var, if set.
        :param using: Name of the vector to search, for Qdrant collections with several named vectors.
        :param node_label: Only match nodes with this label (e.g. ``"Chunk"``). Faster on large graphs.
        :param retrieval_query: Cypher run for each match, starting from ``node`` and ``score``. Its columns become
            the Document: ``text_field`` is the content, the rest is meta.
        :param return_properties: Node properties to return (without ``retrieval_query``). Default: all, minus
            embeddings.
        :param text_field: Node property (or ``retrieval_query`` column) that becomes ``Document.content``.
        :param text_embedder: A Haystack text embedder used to embed the query when ``run()`` gets no
            ``query_embedding``. Must match the model used for the Qdrant vectors.
        :param top_k: Default number of results.
        :param cypher_version: If set (e.g. ``"25"``), prefixes the Neo4j query with ``CYPHER <version>``.
        """
        qdrant_import.check()

        if not url:
            msg = "url is required."
            raise ValueError(msg)
        if not collection_name:
            msg = "collection_name is required."
            raise ValueError(msg)
        if not id_property_neo4j:
            msg = "id_property_neo4j is required."
            raise ValueError(msg)
        if (qdrant_url is None) == (qdrant_path is None):
            msg = "Give exactly one of qdrant_url (a Qdrant server or ':memory:') and qdrant_path (a local Qdrant)."
            raise ValueError(msg)
        if retrieval_query is not None and not retrieval_query.strip():
            msg = "retrieval_query must not be empty."
            raise ValueError(msg)
        if retrieval_query is not None and return_properties is not None:
            msg = "Use either retrieval_query or return_properties, not both; choose columns in retrieval_query."
            raise ValueError(msg)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            msg = f"top_k must be a positive integer, got {top_k!r}."
            raise ValueError(msg)
        if not text_field:
            msg = "text_field must be a non-empty string."
            raise ValueError(msg)
        if text_embedder is not None and not callable(getattr(text_embedder, "run", None)):
            msg = "text_embedder must be a Haystack text embedder component with a run(text=...) method."
            raise ValueError(msg)

        self.url = url
        self.username = username
        self.password = password
        self.database = database
        self.qdrant_url = qdrant_url
        self.qdrant_path = qdrant_path
        self.qdrant_api_key = qdrant_api_key
        self.collection_name = collection_name
        self.id_property_neo4j = id_property_neo4j
        self.id_property_external = id_property_external
        self.using = using
        self.node_label = node_label
        self.retrieval_query = retrieval_query
        self.return_properties = return_properties
        self.text_field = text_field
        self.text_embedder = text_embedder
        self.top_k = top_k
        self.cypher_version = cypher_version

        self._driver: neo4j.Driver | None = None
        self._qdrant: Any | None = None
        self._retriever: Any | None = None
        self._embedder_warmed_up = False

    # ------------------------------------------------------------------ lifecycle

    def warm_up(self) -> None:
        """Warm up the embedder, connect to Neo4j and Qdrant and build the neo4j-graphrag retriever. Idempotent."""
        if self.text_embedder is not None and not self._embedder_warmed_up:
            if hasattr(self.text_embedder, "warm_up"):
                self.text_embedder.warm_up()
            self._embedder_warmed_up = True

        if self._retriever is not None:
            return

        api_key = self.qdrant_api_key.resolve_value() if self.qdrant_api_key else None
        if self.qdrant_path is not None:
            qdrant = QdrantClient(path=self.qdrant_path)
        else:
            qdrant = QdrantClient(location=self.qdrant_url, api_key=api_key)

        driver = neo4j.GraphDatabase.driver(
            self.url, auth=(self.username.resolve_value(), self.password.resolve_value())
        )
        if self.cypher_version:
            patch_cypher_version(driver, self.cypher_version)

        try:
            self._retriever = QdrantNeo4jRetriever(
                driver=driver,
                client=qdrant,
                collection_name=self.collection_name,
                id_property_neo4j=self.id_property_neo4j,
                id_property_external=self.id_property_external,
                using=self.using,
                return_properties=self.return_properties,
                retrieval_query=self.retrieval_query,
                result_formatter=self._format_record,
                neo4j_database=self.database,
                node_label_neo4j=self.node_label,
            )
        except Exception:
            driver.close()
            qdrant.close()
            raise
        self._driver = driver
        self._qdrant = qdrant

    def close(self) -> None:
        """Close the Neo4j driver and the Qdrant client. The next ``run()`` or ``warm_up()`` reconnects."""
        if self._driver is not None:
            self._driver.close()
        if self._qdrant is not None:
            self._qdrant.close()
        self._driver = None
        self._qdrant = None
        self._retriever = None

    # ------------------------------------------------------------------ run

    @component.output_types(documents=list[Document])
    def run(
        self,
        query: str | None = None,
        query_embedding: list[float] | None = None,
        top_k: int | None = None,
    ) -> dict[str, list[Document]]:
        """
        Search Qdrant and return the matching Neo4j nodes as Documents, best match first.

        :param query: The query text, embedded with ``text_embedder`` if ``query_embedding`` is not given.
        :param query_embedding: Precomputed query embedding. Skips the ``text_embedder``.
        :param top_k: Number of Qdrant matches. Defaults to the ``top_k`` set at init. Matches whose node isn't
            found in Neo4j are left out.
        :returns: ``{"documents": [...]}``, with the Qdrant score in ``Document.score``.
        """
        if query_embedding is None:
            if self.text_embedder is None or query is None:
                msg = "Give query_embedding, or a query together with a text_embedder."
                raise ValueError(msg)
            self.warm_up()
            query_embedding = self.text_embedder.run(text=query)["embedding"]

        self.warm_up()
        result = self._retriever.search(  # type: ignore[union-attr]
            query_vector=list(query_embedding), top_k=top_k if top_k is not None else self.top_k
        )
        documents = [item.metadata[_DOCUMENT_KEY] for item in result.items]
        documents.sort(key=lambda d: d.score if d.score is not None else float("-inf"), reverse=True)
        return {"documents": documents}

    def _format_record(self, record: Any) -> RetrieverResultItem:
        document = record_to_document(record, text_field=self.text_field, columns=self.retrieval_query is not None)
        return RetrieverResultItem(content=document.content or "", metadata={_DOCUMENT_KEY: document})

    # ------------------------------------------------------------------ serialization

    def to_dict(self) -> dict[str, Any]:
        """Serialize this component to a dictionary. Secrets are stored as env-var references only."""
        embedder = (
            component_to_dict(obj=self.text_embedder, name="text_embedder") if self.text_embedder is not None else None
        )
        return default_to_dict(
            self,
            url=self.url,
            username=self.username.to_dict(),
            password=self.password.to_dict(),
            database=self.database,
            qdrant_url=self.qdrant_url,
            qdrant_path=self.qdrant_path,
            qdrant_api_key=self.qdrant_api_key.to_dict() if self.qdrant_api_key else None,
            collection_name=self.collection_name,
            id_property_neo4j=self.id_property_neo4j,
            id_property_external=self.id_property_external,
            using=self.using,
            node_label=self.node_label,
            retrieval_query=self.retrieval_query,
            return_properties=self.return_properties,
            text_field=self.text_field,
            text_embedder=embedder,
            top_k=self.top_k,
            cypher_version=self.cypher_version,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Neo4jQdrantRetriever:
        """Deserialize this component from a dictionary (``data`` is not modified)."""
        data = copy.deepcopy(data)
        params = data.get("init_parameters", {})
        deserialize_secrets_inplace(params, keys=["username", "password", "qdrant_api_key"])
        if params.get("text_embedder") is not None:
            deserialize_component_inplace(params, key="text_embedder")
        return default_from_dict(cls, data)
