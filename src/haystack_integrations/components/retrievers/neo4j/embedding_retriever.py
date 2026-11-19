# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
``Neo4jEmbeddingRetriever``: vector search over a ``Neo4jDocumentStore``.

Ported from the community ``neo4j-haystack`` package (``neo4j_haystack.components.neo4j_retriever``).
"""

import copy
from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict

from haystack_integrations.document_stores.neo4j import Neo4jDocumentStore


@component
class Neo4jEmbeddingRetriever:
    """
    Retrieves the Documents most similar to a query embedding from a ``Neo4jDocumentStore``.

    ```python
    from haystack import Pipeline
    from haystack_integrations.components.embedders.sentence_transformers import SentenceTransformersTextEmbedder
    from haystack_integrations.components.retrievers.neo4j import Neo4jEmbeddingRetriever
    from haystack_integrations.document_stores.neo4j import Neo4jDocumentStore

    document_store = Neo4jDocumentStore(url="bolt://localhost:7687", embedding_dim=384)

    pipeline = Pipeline()
    embedder = SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    pipeline.add_component("text_embedder", embedder)
    pipeline.add_component("retriever", Neo4jEmbeddingRetriever(document_store=document_store))
    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")

    result = pipeline.run(
        {
            "text_embedder": {"text": "Query to be embedded"},
            "retriever": {
                "top_k": 5,
                "filters": {"field": "meta.release_date", "operator": "==", "value": "2018-12-09"},
            },
        }
    )
    documents = result["retriever"]["documents"]
    ```
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        document_store: Neo4jDocumentStore,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
        scale_score: bool = True,
        return_embedding: bool = False,
        expand_top_k: int | None = None,
    ):
        """
        :param document_store: The ``Neo4jDocumentStore`` to search.
        :param filters: Default filters, applied to the vector search results. ``run(filters=...)`` replaces them.
        :param top_k: Default number of Documents to return.
        :param scale_score: Scale scores to [0, 1].
        :param return_embedding: Include embeddings in the returned Documents.
        :param expand_top_k: Candidates fetched from the vector index before filtering. Default with filters:
            ``max(10 * top_k, 100)``. Raise it if filtered searches return fewer than ``top_k`` Documents.
        :raises ValueError: If ``document_store`` isn't a ``Neo4jDocumentStore``.
        """
        if not isinstance(document_store, Neo4jDocumentStore):
            msg = "document_store must be an instance of Neo4jDocumentStore"
            raise ValueError(msg)

        self._document_store = document_store
        self._filters = filters
        self._top_k = top_k
        self._scale_score = scale_score
        self._return_embedding = return_embedding
        self._expand_top_k = expand_top_k

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component, including its document store."""
        return default_to_dict(
            self,
            document_store=self._document_store.to_dict(),
            filters=self._filters,
            top_k=self._top_k,
            scale_score=self._scale_score,
            return_embedding=self._return_embedding,
            expand_top_k=self._expand_top_k,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Neo4jEmbeddingRetriever":
        """Deserialize the component (``data`` is not modified)."""
        data = copy.deepcopy(data)
        init_params = data["init_parameters"]
        init_params["document_store"] = Neo4jDocumentStore.from_dict(init_params["document_store"])
        return default_from_dict(cls, data)

    @component.output_types(documents=list[Document])
    def run(  # noqa: PLR0913, PLR0917
        self,
        query_embedding: list[float],
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        scale_score: bool | None = None,
        return_embedding: bool | None = None,
        expand_top_k: int | None = None,
    ) -> dict[str, list[Document]]:
        """
        Retrieve Documents by vector similarity. Arguments left as ``None`` use the values from ``__init__``.

        :param query_embedding: Embedding of the query.
        :param filters: Filters applied after the vector search. Replace the default filters.
        :param top_k: Maximum number of Documents to return.
        :param scale_score: Scale scores to [0, 1].
        :param return_embedding: Include embeddings in the returned Documents.
        :param expand_top_k: Candidates fetched from the vector index before filtering.
        :returns: ``{"documents": [...]}``, most similar first.
        """
        docs = self._document_store.query_by_embedding(
            query_embedding=query_embedding,
            filters=filters if filters is not None else self._filters,
            top_k=top_k if top_k is not None else self._top_k,
            scale_score=scale_score if scale_score is not None else self._scale_score,
            return_embedding=return_embedding if return_embedding is not None else self._return_embedding,
            expand_top_k=expand_top_k if expand_top_k is not None else self._expand_top_k,
        )
        return {"documents": docs}
