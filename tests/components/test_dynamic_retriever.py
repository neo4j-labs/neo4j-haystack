# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Tests for Neo4jDynamicDocumentRetriever.

Ported from the community neo4j-haystack package (tests/neo4j_haystack/components/test_neo4j_dynamic_retriever.py).
Tests marked ``neo4j`` need a local Neo4j (see tests/conftest.py).
"""

from unittest import mock

import pytest
from haystack import ComponentError, Document, Pipeline, component

from haystack_integrations.common.neo4j.client import Neo4jClient, Neo4jClientConfig
from haystack_integrations.components.retrievers.neo4j import Neo4jDynamicDocumentRetriever
from tests.conftest import INDEX, LABEL

MODULE = "haystack_integrations.components.retrievers.neo4j.dynamic_retriever"


@component
class YearProvider:
    @component.output_types(year_start=int, year_end=int)
    def run(self, year_start: int, year_end: int):
        return {"year_start": year_start, "year_end": year_end}


# ---------------------------------------------------------------------------------------------------- unit (no DB)


@mock.patch(f"{MODULE}.Neo4jClient", spec=Neo4jClient)
def test_document_retriever_to_dict(neo4j_client_mock):
    neo4j_client = neo4j_client_mock.return_value
    client_config = mock.Mock(spec=Neo4jClientConfig)
    client_config.to_dict.return_value = {"mock": "mock"}

    retriever = Neo4jDynamicDocumentRetriever(
        client_config=client_config,
        query="cypher",
        runtime_parameters=["year"],
        doc_node_name="doc",
        compose_doc_from_result=True,
        verify_connectivity=True,
    )

    assert retriever.to_dict() == {
        "type": f"{MODULE}.Neo4jDynamicDocumentRetriever",
        "init_parameters": {
            "client_config": {"mock": "mock"},
            "query": "cypher",
            "runtime_parameters": ["year"],
            "doc_node_name": "doc",
            "compose_doc_from_result": True,
            "verify_connectivity": True,
        },
    }
    neo4j_client.verify_connectivity.assert_called_once()


@mock.patch.object(Neo4jClientConfig, "from_dict")
@mock.patch(f"{MODULE}.Neo4jClient", spec=Neo4jClient)
def test_document_retriever_from_dict(neo4j_client_mock, from_dict_mock):
    neo4j_client = neo4j_client_mock.return_value
    expected_client_config = mock.Mock(spec=Neo4jClientConfig)
    from_dict_mock.return_value = expected_client_config

    data = {
        "type": f"{MODULE}.Neo4jDynamicDocumentRetriever",
        "init_parameters": {
            "query": "cypher",
            "runtime_parameters": ["year"],
            "doc_node_name": "doc",
            "compose_doc_from_result": True,
            "verify_connectivity": True,
            "client_config": {"mock": "mock"},
        },
    }

    retriever = Neo4jDynamicDocumentRetriever.from_dict(data)

    assert data["init_parameters"]["client_config"] == {"mock": "mock"}  # input not modified
    assert retriever._query == "cypher"
    assert retriever._client_config == expected_client_config
    assert retriever._runtime_parameters == ["year"]
    assert retriever._doc_node_name == "doc"
    assert retriever._compose_doc_from_result is True
    assert retriever._verify_connectivity is True
    neo4j_client.verify_connectivity.assert_called_once()


def test_document_composition_must_be_configured(neo4j_env):
    with pytest.raises(ComponentError, match="composed"):
        Neo4jDynamicDocumentRetriever(client_config=Neo4jClientConfig(), doc_node_name=None)


def test_query_is_required(neo4j_env):
    with pytest.raises(ValueError, match="query"):
        Neo4jDynamicDocumentRetriever(client_config=Neo4jClientConfig()).run()


def test_runtime_parameters_become_input_sockets(neo4j_env):
    retriever = Neo4jDynamicDocumentRetriever(client_config=Neo4jClientConfig(), runtime_parameters=["year"])
    pipeline = Pipeline()
    pipeline.add_component("retriever", retriever)
    assert {"query", "parameters", "year"} <= set(pipeline.inputs()["retriever"])
    assert set(pipeline.outputs()["retriever"]) == {"documents"}


@pytest.mark.parametrize("name", ["query", "parameters"])
def test_runtime_parameters_cannot_shadow_run_inputs(neo4j_env, name):
    # https://github.com/prosto/neo4j-haystack/issues/4: Haystack's error was
    # "set_input_types() cannot override the parameters of the 'run' method"; now the message says what to do.
    with pytest.raises(ValueError, match="already inputs of run"):
        Neo4jDynamicDocumentRetriever(client_config=Neo4jClientConfig(), runtime_parameters=["year", name])


# ---------------------------------------------------------------------------------------------------- with Neo4j


@pytest.mark.neo4j
def test_retrieve_all_documents(client_config, stored_documents):
    retriever = Neo4jDynamicDocumentRetriever(
        client_config=client_config, doc_node_name="doc", verify_connectivity=True
    )

    documents: list[Document] = retriever.run(query=f"MATCH (doc:{LABEL}) RETURN doc")["documents"]

    assert len(documents) == 9


@pytest.mark.neo4j
def test_compose_docs_from_result(client_config, stored_documents):
    query = f"""MATCH (doc:{LABEL})
            WITH doc, 10 as score
            RETURN doc.id as id, doc.content as content, score"""

    retriever = Neo4jDynamicDocumentRetriever(
        client_config=client_config, query=query, compose_doc_from_result=True, verify_connectivity=True
    )
    documents: list[Document] = retriever.run()["documents"]

    assert len(documents) == 9
    for doc in documents:
        assert doc.id
        assert doc.content
        assert doc.score == 10
        assert not doc.meta


@pytest.mark.neo4j
def test_filter_query(client_config, stored_documents):
    retriever = Neo4jDynamicDocumentRetriever(
        client_config=client_config, doc_node_name="doc", verify_connectivity=True
    )

    documents: list[Document] = retriever.run(
        query=f"""MATCH (doc:{LABEL})
            WHERE doc.year > $year OR doc.year is NULL
            RETURN doc""",
        parameters={"year": 2020},
    )["documents"]

    assert len(documents) == 6
    for doc in documents:
        assert doc.meta.get("year", -1) != 2020


@pytest.mark.neo4j
def test_pipeline_execution(client_config, stored_documents):
    retriever = Neo4jDynamicDocumentRetriever(
        client_config=client_config,
        runtime_parameters=["year_start", "year_end"],
        doc_node_name="doc",
        verify_connectivity=True,
    )
    query = f"""MATCH (doc:{LABEL})
            WHERE (doc.year >= $year_start and doc.year <= $year_end) AND doc.month = $month
            RETURN doc LIMIT $num_return"""

    pipeline = Pipeline()
    pipeline.add_component("year_provider", YearProvider())
    pipeline.add_component("retriever", retriever)
    pipeline.connect("year_provider.year_start", "retriever.year_start")
    pipeline.connect("year_provider.year_end", "retriever.year_end")

    result = pipeline.run(
        data={
            "year_provider": {"year_start": 2020, "year_end": 2021},
            "retriever": {"query": query, "parameters": {"month": "02", "num_return": 2}},
        }
    )

    documents = result["retriever"]["documents"]
    assert len(documents) == 2
    for doc in documents:
        assert doc.meta.get("year") == 2021


@pytest.mark.neo4j
def test_parameters_win_over_runtime_parameters(client_config, stored_documents):
    retriever = Neo4jDynamicDocumentRetriever(client_config=client_config, runtime_parameters=["year"])
    documents = retriever.run(
        query=f"MATCH (doc:{LABEL}) WHERE doc.year = $year RETURN doc", parameters={"year": 2021}, year=2020
    )["documents"]
    assert {doc.meta["year"] for doc in documents} == {2021}


@pytest.mark.neo4j
def test_vector_query_in_pipeline(client_config, stored_documents):
    @component
    class Embedder:
        @component.output_types(embedding=list[float])
        def run(self, text: str):
            return {"embedding": [1.0, 0.0, 0.0] if text == "foo" else [0.0, 0.0, 1.0]}

    retriever = Neo4jDynamicDocumentRetriever(
        client_config=client_config,
        runtime_parameters=["query_embedding"],
        query=f"""
            CALL db.index.vector.queryNodes('{INDEX}', $top_k, $query_embedding) YIELD node AS doc, score
            RETURN doc{{.*, score}} ORDER BY score DESC
        """,
    )
    pipeline = Pipeline()
    pipeline.add_component("embedder", Embedder())
    pipeline.add_component("retriever", retriever)
    pipeline.connect("embedder.embedding", "retriever.query_embedding")

    result = pipeline.run({"embedder": {"text": "foo"}, "retriever": {"parameters": {"top_k": 2}}})
    assert [doc.meta["year"] for doc in result["retriever"]["documents"]] == [2020, 2020]


@pytest.mark.neo4j
def test_retriever_in_saved_pipeline(client_config, stored_documents):
    pipeline = Pipeline()
    pipeline.add_component(
        "retriever",
        Neo4jDynamicDocumentRetriever(client_config=client_config, query=f"MATCH (doc:{LABEL}) RETURN doc"),
    )
    loaded = Pipeline.loads(pipeline.dumps())
    assert len(loaded.run({"retriever": {}})["retriever"]["documents"]) == 9
