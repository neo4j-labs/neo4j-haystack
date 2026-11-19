# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Tests for Neo4jQueryReader.

Ported from the community neo4j-haystack package (tests/neo4j_haystack/components/test_neo4j_query_reader.py).
Tests marked ``neo4j`` need a local Neo4j (see tests/conftest.py).
"""

from unittest import mock

import neo4j
import pytest
from haystack import Pipeline

from haystack_integrations.common.neo4j.client import Neo4jClient, Neo4jClientConfig
from haystack_integrations.components.connectors.neo4j import Neo4jQueryReader
from tests.conftest import LABEL

MODULE = "haystack_integrations.components.connectors.neo4j.query_reader"

# ---------------------------------------------------------------------------------------------------- unit (no DB)


@mock.patch(f"{MODULE}.Neo4jClient", spec=Neo4jClient)
def test_neo4j_query_reader_to_dict(neo4j_client_mock):
    neo4j_client = neo4j_client_mock.return_value
    client_config = mock.Mock(spec=Neo4jClientConfig)
    client_config.to_dict.return_value = {"mock": "mock"}

    reader = Neo4jQueryReader(
        client_config=client_config,
        query="cypher",
        runtime_parameters=["year"],
        verify_connectivity=True,
        raise_on_failure=False,
    )

    assert reader.to_dict() == {
        "type": f"{MODULE}.Neo4jQueryReader",
        "init_parameters": {
            "client_config": {"mock": "mock"},
            "query": "cypher",
            "runtime_parameters": ["year"],
            "verify_connectivity": True,
            "raise_on_failure": False,
        },
    }
    neo4j_client.verify_connectivity.assert_called_once()


@mock.patch.object(Neo4jClientConfig, "from_dict")
@mock.patch(f"{MODULE}.Neo4jClient", spec=Neo4jClient)
def test_neo4j_query_reader_from_dict(neo4j_client_mock, from_dict_mock):
    neo4j_client = neo4j_client_mock.return_value
    expected_client_config = mock.Mock(spec=Neo4jClientConfig)
    from_dict_mock.return_value = expected_client_config

    data = {
        "type": f"{MODULE}.Neo4jQueryReader",
        "init_parameters": {
            "query": "cypher",
            "runtime_parameters": ["year"],
            "verify_connectivity": True,
            "raise_on_failure": False,
            "client_config": {"mock": "mock"},
        },
    }

    reader = Neo4jQueryReader.from_dict(data)

    assert data["init_parameters"]["client_config"] == {"mock": "mock"}  # input not modified
    assert reader._query == "cypher"
    assert reader._client_config == expected_client_config
    assert reader._runtime_parameters == ["year"]
    assert reader._verify_connectivity is True
    assert reader._raise_on_failure is False
    neo4j_client.verify_connectivity.assert_called_once()


def test_query_is_required(neo4j_env):
    with pytest.raises(ValueError, match="query"):
        Neo4jQueryReader(client_config=Neo4jClientConfig()).run()


def test_sockets(neo4j_env):
    pipeline = Pipeline()
    pipeline.add_component("reader", Neo4jQueryReader(client_config=Neo4jClientConfig(), runtime_parameters=["year"]))
    assert {"query", "parameters", "year"} <= set(pipeline.inputs()["reader"])
    assert set(pipeline.outputs()["reader"]) == {"records", "first_record", "error", "error_message"}


@pytest.mark.parametrize("name", ["query", "parameters"])
def test_runtime_parameters_cannot_shadow_run_inputs(neo4j_env, name):
    # https://github.com/prosto/neo4j-haystack/issues/4: Haystack's error was
    # "set_input_types() cannot override the parameters of the 'run' method"; now the message says what to do.
    with pytest.raises(ValueError, match="already inputs of run"):
        Neo4jQueryReader(client_config=Neo4jClientConfig(), runtime_parameters=["year", name])


# ---------------------------------------------------------------------------------------------------- with Neo4j


@pytest.mark.neo4j
def test_query_reader(client_config, stored_documents):
    query = f"MATCH (doc:{LABEL}) WHERE doc.year=$year RETURN doc.name as name, doc.year as year ORDER BY name"
    reader = Neo4jQueryReader(
        client_config=client_config, query=query, verify_connectivity=True, runtime_parameters=["year"]
    )

    result = reader.run(year=2020)

    assert result["records"] == [
        {"name": "name_0", "year": 2020},
        {"name": "name_1", "year": 2020},
        {"name": "name_2", "year": 2020},
    ]


@pytest.mark.neo4j
def test_query_reader_single_record(client_config, stored_documents):
    reader = Neo4jQueryReader(client_config=client_config, verify_connectivity=True)

    result = reader.run(
        query=f"MATCH (doc:{LABEL} {{name: $name, year: 2020}}) RETURN doc.name as name, doc.year as year",
        parameters={"name": "name_1"},
    )

    assert result["first_record"] == {"name": "name_1", "year": 2020}


@pytest.mark.neo4j
def test_query_reader_no_records(client_config, stored_documents):
    reader = Neo4jQueryReader(client_config=client_config)
    assert reader.run(query=f"MATCH (doc:{LABEL} {{year: 1900}}) RETURN doc") == {"records": [], "first_record": None}


@pytest.mark.neo4j
def test_query_reader_error_result(client_config, stored_documents):
    reader = Neo4jQueryReader(client_config=client_config, raise_on_failure=False)

    result = reader.run(
        query=f"MATCH (doc:{LABEL} {{name: $name}}) RETURN_ doc.name as name, doc.year as year",
        parameters={"name": "name_1"},
    )

    assert "Invalid input 'RETURN_'" in result["error_message"]
    assert isinstance(result["error"], neo4j.exceptions.CypherSyntaxError)


@pytest.mark.neo4j
def test_query_reader_raises_error(client_config, stored_documents):
    reader = Neo4jQueryReader(client_config=client_config, raise_on_failure=True)

    with pytest.raises(neo4j.exceptions.CypherSyntaxError):
        reader.run(
            query=f"MATCH (doc:{LABEL} {{name: $name}}) RETURN_ doc.name as name, doc.year as year",
            parameters={"name": "name_1"},
        )


@pytest.mark.neo4j
def test_query_reader_in_saved_pipeline(client_config, stored_documents):
    pipeline = Pipeline()
    pipeline.add_component(
        "reader",
        Neo4jQueryReader(
            client_config=client_config,
            query=f"MATCH (doc:{LABEL}) WHERE doc.year = $year RETURN count(doc) AS n",
            runtime_parameters=["year"],
        ),
    )
    loaded = Pipeline.loads(pipeline.dumps())
    assert loaded.run({"reader": {"year": 2021}})["reader"]["first_record"] == {"n": 3}
