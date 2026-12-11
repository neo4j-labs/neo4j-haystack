# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
``Neo4jDynamicDocumentRetriever``: retrieve Documents with your own Cypher query.

Ported from the community ``neo4j-haystack`` package (``neo4j_haystack.components.neo4j_retriever``).
"""

import copy
from typing import Any, cast

from haystack import ComponentError, Document, component, default_from_dict, default_to_dict

from haystack_integrations.common.neo4j.client import Neo4jClient, Neo4jClientConfig
from haystack_integrations.common.neo4j.utils import check_runtime_parameters


@component
class Neo4jDynamicDocumentRetriever:
    """
    Runs a Cypher query and turns each result row into a ``Document``.

    Two ways to build Documents from the rows:

    1. From a returned node (default): ``doc_node_name="doc"`` takes the properties of the ``doc`` column.

    ```python
    retriever = Neo4jDynamicDocumentRetriever(client_config=Neo4jClientConfig(), doc_node_name="doc")
    result = retriever.run(
        query="MATCH (doc:Document) WHERE doc.year > $year OR doc.year IS NULL RETURN doc",
        parameters={"year": 2020},
    )
    ```

    2. From the returned columns: ``compose_doc_from_result=True`` uses each row's columns as Document fields
       (``id``, ``content``, ``score``; anything else becomes meta).

    ```python
    retriever = Neo4jDynamicDocumentRetriever(client_config=Neo4jClientConfig(), compose_doc_from_result=True)
    result = retriever.run(
        query="MATCH (doc:Document) RETURN doc.id AS id, doc.content AS content, doc.year AS year",
    )
    ```

    Query parameters come from ``run(parameters=...)`` and from pipeline connections. Names listed in
    ``runtime_parameters`` become input sockets, so other components can feed them:

    ```python
    retriever = Neo4jDynamicDocumentRetriever(
        client_config=Neo4jClientConfig(),
        runtime_parameters=["query_embedding"],
        query='''
            CALL db.index.vector.queryNodes("document-embeddings", 5, $query_embedding)
            YIELD node AS doc, score
            RETURN doc{.*, score}
        ''',
    )
    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    ```

    If a name is in both, ``parameters`` wins.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        client_config: Neo4jClientConfig,
        query: str | None = None,
        runtime_parameters: list[str] | None = None,
        doc_node_name: str | None = "doc",
        compose_doc_from_result: bool = False,
        verify_connectivity: bool = False,
    ):
        """
        :param client_config: How to connect to Neo4j.
        :param query: Default Cypher query. Can also be passed to ``run``.
        :param runtime_parameters: Query parameter names to expose as input sockets.
        :param doc_node_name: Result column holding the Document node.
        :param compose_doc_from_result: Build Documents from the result columns instead (``doc_node_name`` ignored).
        :param verify_connectivity: Check the connection on creation.
        :raises ComponentError: If neither ``compose_doc_from_result`` nor ``doc_node_name`` is set.
        """
        if not compose_doc_from_result and not doc_node_name:
            msg = (
                "Please specify how Document is being composed out of Neo4j query response. "
                "With `compose_doc_from_result` set to `True` documents will be created out of properties/keys "
                "returned by the query."
            )
            raise ComponentError(msg)

        self._client_config = client_config
        self._query = query
        self._runtime_parameters = runtime_parameters or []
        check_runtime_parameters(self._runtime_parameters)
        self._doc_node_name = doc_node_name
        self._compose_doc_from_result = compose_doc_from_result
        self._verify_connectivity = verify_connectivity

        self._neo4j_client = Neo4jClient(client_config)

        component.set_input_types(self, **dict.fromkeys(self._runtime_parameters, Any | None))
        component.set_output_types(self, documents=list[Document])

        if verify_connectivity:
            self._neo4j_client.verify_connectivity()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component."""
        return default_to_dict(
            self,
            client_config=self._client_config.to_dict(),
            query=self._query,
            runtime_parameters=self._runtime_parameters,
            doc_node_name=self._doc_node_name,
            compose_doc_from_result=self._compose_doc_from_result,
            verify_connectivity=self._verify_connectivity,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Neo4jDynamicDocumentRetriever":
        """Deserialize the component (``data`` is not modified)."""
        data = copy.deepcopy(data)
        data["init_parameters"]["client_config"] = Neo4jClientConfig.from_dict(data["init_parameters"]["client_config"])
        return default_from_dict(cls, data)

    def run(self, query: str | None = None, parameters: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        """
        Run the Cypher query and return Documents.

        :param query: Cypher query; defaults to the one from ``__init__``.
        :param parameters: Query parameters.
        :param kwargs: Values for ``runtime_parameters`` from connected components.
        :returns: ``{"documents": [...]}``
        :raises ValueError: If there is no query.
        """
        query = query or self._query
        if query is None:
            msg = (
                "`query` is mandatory input and should be provided either in component's constructor, pipeline input "
                "or connection"
            )
            raise ValueError(msg)

        parameters_combined = {**kwargs, **(parameters or {})}

        documents: list[Document] = []
        for record in self._neo4j_client.query_nodes(query, parameters_combined):
            data = record.data()
            document_dict = data if self._compose_doc_from_result else data.get(cast(str, self._doc_node_name))
            documents.append(Document.from_dict(document_dict))

        return {"documents": documents}
