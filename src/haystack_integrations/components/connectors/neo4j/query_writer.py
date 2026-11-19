# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
``Neo4jQueryWriter``: run a write Cypher query.

Ported from the community ``neo4j-haystack`` package (``neo4j_haystack.components.neo4j_query_writer``).
"""

import copy
import logging
from typing import Any

from haystack import component, default_from_dict, default_to_dict

from haystack_integrations.common.neo4j.client import Neo4jClient, Neo4jClientConfig
from haystack_integrations.common.neo4j.serialization import Neo4jQueryParametersMarshaller, QueryParametersMarshaller
from haystack_integrations.common.neo4j.utils import check_runtime_parameters

logger = logging.getLogger(__name__)


@component
class Neo4jQueryWriter:
    """
    Runs a Cypher query in a write transaction. Unlike ``DocumentWriter`` it can write anything: Documents plus
    extra nodes and relationships, chat history, etc.

    ```python
    from haystack_integrations.components.connectors.neo4j import Neo4jClientConfig, Neo4jQueryWriter

    writer = Neo4jQueryWriter(client_config=Neo4jClientConfig("bolt://localhost:7687"), runtime_parameters=["document"])
    result = writer.run(
        query="MERGE (doc:Document {id: $document.id}) SET doc.content = $document.content, doc.year = $document.year",
        document=Document(content="beautiful graph", meta={"year": 2024}),
    )
    # {"query_status": "success"}
    ```

    On failure it raises by default; with ``raise_on_failure=False`` it returns
    ``{"query_status": "error", "error_message": ..., "error": ...}``.

    Query parameters may be plain values, dicts, lists, ``Document`` (flattened: meta keys at the top level),
    ``ChatMessage`` or other dataclasses. Names in ``runtime_parameters`` become input sockets.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        client_config: Neo4jClientConfig,
        query: str | None = None,
        runtime_parameters: list[str] | None = None,
        verify_connectivity: bool = False,
        raise_on_failure: bool = True,
        query_parameters_marshaller: QueryParametersMarshaller | None = None,
    ):
        """
        :param client_config: How to connect to Neo4j.
        :param query: Default Cypher query. Can also be passed to ``run``.
        :param runtime_parameters: Query parameter names to expose as input sockets.
        :param verify_connectivity: Check the connection on creation.
        :param raise_on_failure: Raise when the query fails, instead of returning ``query_status="error"``.
        :param query_parameters_marshaller: Converts parameter values for the driver. Not serialized by ``to_dict``.
        """
        self._client_config = client_config
        self._query = query
        self._runtime_parameters = runtime_parameters or []
        check_runtime_parameters(self._runtime_parameters)
        self._verify_connectivity = verify_connectivity
        self._raise_on_failure = raise_on_failure

        self._neo4j_client = Neo4jClient(client_config)
        self._query_parameters_marshaller = query_parameters_marshaller or Neo4jQueryParametersMarshaller()

        component.set_input_types(self, **dict.fromkeys(self._runtime_parameters, Any | None))
        component.set_output_types(self, query_status=str, error=Exception | None, error_message=str | None)

        if verify_connectivity:
            self._neo4j_client.verify_connectivity()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component."""
        return default_to_dict(
            self,
            client_config=self._client_config.to_dict(),
            query=self._query,
            runtime_parameters=self._runtime_parameters,
            verify_connectivity=self._verify_connectivity,
            raise_on_failure=self._raise_on_failure,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Neo4jQueryWriter":
        """Deserialize the component (``data`` is not modified)."""
        data = copy.deepcopy(data)
        data["init_parameters"]["client_config"] = Neo4jClientConfig.from_dict(data["init_parameters"]["client_config"])
        return default_from_dict(cls, data)

    def run(self, query: str | None = None, parameters: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        """
        Run the Cypher query in a write transaction.

        :param query: Cypher query; defaults to the one from ``__init__``.
        :param parameters: Query parameters. Win over ``kwargs`` with the same name.
        :param kwargs: Values for ``runtime_parameters`` from connected components.
        :returns: ``{"query_status": "success"}``, or ``{"query_status": "error", "error_message": ..., "error": ...}``
            when the query fails and ``raise_on_failure`` is ``False``.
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

        try:
            self._neo4j_client.execute_write(
                query, parameters=self._query_parameters_marshaller.marshal(parameters_combined)
            )
            return {"query_status": "success"}
        except Exception as ex:
            if self._raise_on_failure:
                logger.error("Couldn't execute Neo4j write query %s", ex)
                raise
            return {"query_status": "error", "error_message": str(ex), "error": ex}
