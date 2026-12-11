# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Tests for Neo4jQueryWriter and the query-parameter marshaller it uses.

Ported from the community neo4j-haystack package (tests/neo4j_haystack/components/test_neo4j_query_writer.py).
Tests marked ``neo4j`` need a local Neo4j (see tests/conftest.py).
"""

from dataclasses import dataclass
from typing import Any
from unittest import mock

import pytest
from haystack import Document, Pipeline, component
from haystack.dataclasses import ChatMessage

from haystack_integrations.common.neo4j.client import Neo4jClient, Neo4jClientConfig
from haystack_integrations.common.neo4j.serialization import Neo4jQueryParametersMarshaller
from haystack_integrations.components.connectors.neo4j import Neo4jQueryWriter
from tests.conftest import LABEL

MODULE = "haystack_integrations.components.connectors.neo4j.query_writer"
PERSON, SESSION, MESSAGE = "HaystackTestPerson", "HaystackTestSession", "HaystackTestChatMessage"


@component
class YearProvider:
    @component.output_types(year_start=int, year_end=int)
    def run(self, year_start: int, year_end: int):
        return {"year_start": year_start, "year_end": year_end}


@pytest.fixture
def writer_cleanup(neo4j_client, doc_store):
    """Removes the extra test labels this file creates (``doc_store`` removes ``LABEL`` nodes)."""
    yield
    for label in (PERSON, SESSION, MESSAGE):
        neo4j_client.execute_write(f"MATCH (n:{label}) DETACH DELETE n")


def _node(neo4j_client: Neo4jClient, query: str, **parameters: Any) -> dict[str, Any]:
    records = list(neo4j_client.query_nodes(query, parameters=parameters))
    assert len(records) == 1
    return records[0].data()


# ---------------------------------------------------------------------------------------------------- unit (no DB)


def test_marshaller_converts_documents_messages_and_dataclasses():
    @dataclass
    class Point:
        x: float
        y: float

    params = {
        "doc": Document(id="1", content="c", meta={"year": 2024}),
        "messages": [ChatMessage.from_user("hi")],
        "point": Point(1.0, 2.0),
        "nested": {"tuple": (1, 2), "plain": "x"},
    }
    out = Neo4jQueryParametersMarshaller().marshal(params)

    assert out["doc"]["id"] == "1"
    assert out["doc"]["year"] == 2024  # Document is flattened: meta keys at the top level
    assert out["messages"][0]["role"] == "user"
    assert out["messages"][0]["content"][0]["text"] == "hi"
    assert out["point"] == {"x": 1.0, "y": 2.0}
    assert out["nested"] == {"tuple": [1, 2], "plain": "x"}


@mock.patch(f"{MODULE}.Neo4jClient", spec=Neo4jClient)
def test_neo4j_query_writer_to_dict(neo4j_client_mock):
    neo4j_client = neo4j_client_mock.return_value
    client_config = mock.Mock(spec=Neo4jClientConfig)
    client_config.to_dict.return_value = {"mock": "mock"}

    writer = Neo4jQueryWriter(
        client_config=client_config,
        query="cypher",
        runtime_parameters=["year"],
        verify_connectivity=True,
        raise_on_failure=False,
    )

    assert writer.to_dict() == {
        "type": f"{MODULE}.Neo4jQueryWriter",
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
def test_neo4j_query_writer_from_dict(neo4j_client_mock, from_dict_mock):
    neo4j_client = neo4j_client_mock.return_value
    expected_client_config = mock.Mock(spec=Neo4jClientConfig)
    from_dict_mock.return_value = expected_client_config

    data = {
        "type": f"{MODULE}.Neo4jQueryWriter",
        "init_parameters": {
            "query": "cypher",
            "runtime_parameters": ["year"],
            "verify_connectivity": True,
            "raise_on_failure": False,
            "client_config": {"mock": "mock"},
        },
    }

    writer = Neo4jQueryWriter.from_dict(data)

    assert data["init_parameters"]["client_config"] == {"mock": "mock"}  # input not modified
    assert writer._query == "cypher"
    assert writer._client_config == expected_client_config
    assert writer._runtime_parameters == ["year"]
    assert writer._verify_connectivity is True
    assert writer._raise_on_failure is False
    neo4j_client.verify_connectivity.assert_called_once()


def test_query_is_required(neo4j_env):
    with pytest.raises(ValueError, match="query"):
        Neo4jQueryWriter(client_config=Neo4jClientConfig()).run()


def test_sockets(neo4j_env):
    pipeline = Pipeline()
    pipeline.add_component("writer", Neo4jQueryWriter(client_config=Neo4jClientConfig(), runtime_parameters=["doc"]))
    assert {"query", "parameters", "doc"} <= set(pipeline.inputs()["writer"])
    assert set(pipeline.outputs()["writer"]) == {"query_status", "error", "error_message"}


@pytest.mark.parametrize("name", ["query", "parameters"])
def test_runtime_parameters_cannot_shadow_run_inputs(neo4j_env, name):
    # https://github.com/prosto/neo4j-haystack/issues/4: Haystack's error was
    # "set_input_types() cannot override the parameters of the 'run' method"; now the message says what to do.
    with pytest.raises(ValueError, match="already inputs of run"):
        Neo4jQueryWriter(client_config=Neo4jClientConfig(), runtime_parameters=["year", name])


# ---------------------------------------------------------------------------------------------------- with Neo4j


@pytest.mark.neo4j
def test_query_writer(client_config, neo4j_client, doc_store):
    doc_id = "t1_123"
    doc_meta = {"year": 2024, "source_url": "https://www.deepset.ai/blog"}

    writer = Neo4jQueryWriter(client_config=client_config, verify_connectivity=True, runtime_parameters=["doc_meta"])
    result = writer.run(
        query=(
            f"MERGE (doc:{LABEL} {{id: $doc_id}})"
            "SET doc += {id: $doc_id, content: $content, year: $doc_meta.year, source_url: $doc_meta.source_url}"
        ),
        parameters={"doc_id": doc_id, "content": "beautiful graph"},
        doc_meta=doc_meta,
    )

    assert result["query_status"] == "success"
    doc = _node(neo4j_client, f"MATCH (doc:{LABEL} {{id: $doc_id}}) RETURN doc", doc_id=doc_id)["doc"]
    assert doc == {
        "id": doc_id,
        "content": "beautiful graph",
        "year": 2024,
        "source_url": "https://www.deepset.ai/blog",
    }


@pytest.mark.neo4j
def test_query_writer_with_document_input(client_config, neo4j_client, doc_store):
    doc_id = "t2_123"
    document = Document(id=doc_id, content="beautiful graph", meta={"year": 2024})

    writer = Neo4jQueryWriter(client_config=client_config, verify_connectivity=True, runtime_parameters=["document"])
    result = writer.run(
        query=(
            f"MERGE (doc:{LABEL} {{id: $document.id}})"
            "SET doc += {id: $document.id, content: $document.content, year: $document.year}"
        ),
        document=document,  # serialized with Document.to_dict
    )

    assert result["query_status"] == "success"
    doc = _node(neo4j_client, f"MATCH (doc:{LABEL} {{id: $doc_id}}) RETURN doc", doc_id=doc_id)["doc"]
    assert Document.from_dict(doc) == document


@pytest.mark.neo4j
def test_query_writer_with_complex_input(client_config, neo4j_client, writer_cleanup):
    @dataclass
    class Coordinates:
        x: float
        y: float

    @dataclass
    class Location:
        area: str
        coordinates: Coordinates

    query = f"""
            MERGE (p:{PERSON} {{name: $name}})
            SET p += {{
                    age: $age,
                    milestones: $milestones,
                    `first_friend.name`: $friends[0].name,
                    `first_friend.age`: $friends[0].age,
                    `location.area`: $location.area,
                    `location.coordinates.x`: $location.coordinates.x,
                    `location.coordinates.y`: $location.coordinates.y
                }}
        """
    writer = Neo4jQueryWriter(client_config=client_config, query=query)

    result = writer.run(
        parameters={
            "name": "emily",
            "age": 30,
            "milestones": ["first", "second"],
            "friends": [{"name": "john", "age": 29}],
            "interests": {"summer": "swimming", "winter": "skiing"},
            "location": Location("Nice", Coordinates(51.4934, 0.0098)),
        }
    )

    assert result["query_status"] == "success"
    person = _node(neo4j_client, f"MATCH (person:{PERSON} {{name: $name}}) RETURN person", name="emily")["person"]
    assert person == {
        "name": "emily",
        "age": 30,
        "milestones": ["first", "second"],
        "first_friend.name": "john",
        "first_friend.age": 29,
        "location.area": "Nice",
        "location.coordinates.x": 51.4934,
        "location.coordinates.y": 0.0098,
    }


@pytest.mark.neo4j
def test_query_writer_with_dataclass_input(client_config, neo4j_client, writer_cleanup):
    session_id = "123"
    chat_messages = [
        ChatMessage.from_system("You are are helpful chatbot"),
        ChatMessage.from_assistant("How can I help you?"),
        ChatMessage.from_user("Tell me your secret"),
    ]
    writer = Neo4jQueryWriter(
        client_config=client_config, verify_connectivity=True, runtime_parameters=["chat_messages"]
    )
    query = f"""
    // Create session node with a related first chat message from the list
    MERGE (session:{SESSION} {{id: $session_id}})
    WITH session
    CREATE (session)-[:FIRST_MESSAGE]->(msg_node:{MESSAGE})
    WITH msg_node
    MATCH (msg_node) SET msg_node += {{ role: $chat_messages[0].role, content: $chat_messages[0].content[0].text }}
    WITH msg_node as first_message

    // Create remaining chat message nodes
    UNWIND tail($chat_messages) as tail_message
    CREATE (msg_node:{MESSAGE})
    WITH msg_node, tail_message, first_message
    MATCH (msg_node) SET msg_node += {{ role: tail_message.role, content: tail_message.content[0].text }}

    // Connect chat messages with :NEXT_MESSAGE relationship
    WITH collect(msg_node) AS message_nodes, first_message
    WITH [first_message] + message_nodes as all_nodes
    FOREACH (i IN range(0, size(all_nodes)-2)
    | FOREACH (n1 IN [all_nodes[i]]
    | FOREACH (n2 IN [all_nodes[i+1]]
    | CREATE (n1)-[:NEXT_MESSAGE]->(n2))))
    """

    result = writer.run(query=query, parameters={"session_id": session_id}, chat_messages=chat_messages)

    assert result["query_status"] == "success"
    data = _node(
        neo4j_client,
        f"""
        MATCH p = (session:{SESSION} {{id: $session_id}})-[:FIRST_MESSAGE|NEXT_MESSAGE*]->(message)
        WITH session, message ORDER BY length(p)
        RETURN session, collect(message) as messages
        """,
        session_id=session_id,
    )
    assert data["session"] == {"id": session_id}
    assert data["messages"] == [
        {"role": "system", "content": "You are are helpful chatbot"},
        {"role": "assistant", "content": "How can I help you?"},
        {"role": "user", "content": "Tell me your secret"},
    ]


@pytest.mark.neo4j
def test_query_writer_with_non_supported_parameters(client_config, writer_cleanup):
    class Location:  # a plain class: neither dict nor dataclass, so it can't be a query parameter
        def __init__(self, area: str):
            self.area = area

    writer = Neo4jQueryWriter(client_config=client_config, verify_connectivity=True)

    with pytest.raises(ValueError, match="not supported"):
        writer.run(
            query=f"MERGE (p:{PERSON} {{name: $name}}) SET p += {{ area: $location.area }}",
            parameters={"name": "emily", "location": Location("Nice")},
        )


@pytest.mark.neo4j
def test_pipeline_execution(client_config, neo4j_client, doc_store):
    doc_id = "001"
    query = f"CREATE (doc:{LABEL} {{id: $id, content: $content, year_start: $year_start, year_end: $year_end}})"
    writer = Neo4jQueryWriter(
        client_config=client_config, verify_connectivity=True, runtime_parameters=["year_start", "year_end"]
    )

    pipeline = Pipeline()
    pipeline.add_component("year_provider", YearProvider())
    pipeline.add_component("writer", writer)
    pipeline.connect("year_provider.year_start", "writer.year_start")
    pipeline.connect("year_provider.year_end", "writer.year_end")

    pipeline.run(
        data={
            "year_provider": {"year_start": 2017, "year_end": 2024},
            "writer": {"query": query, "parameters": {"id": doc_id, "content": "Hello? Is it transformer?"}},
        }
    )

    doc = _node(neo4j_client, f"MATCH (doc:{LABEL} {{id: $doc_id}}) RETURN doc", doc_id=doc_id)["doc"]
    assert doc == {"id": doc_id, "content": "Hello? Is it transformer?", "year_start": 2017, "year_end": 2024}


@pytest.mark.neo4j
def test_saved_pipeline(client_config, neo4j_client, doc_store):
    pipeline = Pipeline()
    pipeline.add_component("year_provider", YearProvider())
    pipeline.add_component(
        "writer",
        Neo4jQueryWriter(
            client_config=client_config,
            query=f"CREATE (:{LABEL} {{id: $id, year: $year_start}})",
            runtime_parameters=["year_start"],
        ),
    )
    pipeline.connect("year_provider.year_start", "writer.year_start")

    # YearProvider lives in this test module, which Haystack 3's deserialization allowlist doesn't trust by default
    loaded = Pipeline.loads(pipeline.dumps(), allowed_modules=[__name__])
    loaded.run({"year_provider": {"year_start": 2017, "year_end": 2024}, "writer": {"parameters": {"id": "p1"}}})

    assert _node(neo4j_client, f"MATCH (d:{LABEL} {{id: 'p1'}}) RETURN d.year AS year") == {"year": 2017}


@pytest.mark.neo4j
def test_query_writer_raises_on_failure(client_config):
    writer = Neo4jQueryWriter(client_config=client_config, verify_connectivity=False, raise_on_failure=True)

    invalid_query = "CREATE (n:Universe {id=`42`})"  # should be ":" instead of "="
    with pytest.raises(Exception, match="Invalid input"):
        writer.run(invalid_query)


@pytest.mark.neo4j
def test_query_writer_return_on_failure(client_config):
    writer = Neo4jQueryWriter(client_config=client_config, raise_on_failure=False)

    result = writer.run("CREATE (n:Universe {id=`42`})")

    assert result["query_status"] == "error"
    assert "Invalid input" in result["error_message"]
