"""
Tests for Neo4jQdrantRetriever (https://github.com/prosto/neo4j-haystack/issues/7).

Qdrant runs in local on-disk mode (``qdrant_path``), so no Qdrant server is needed. Tests marked ``neo4j`` need a
local Neo4j (see tests/conftest.py).
"""

import pytest

pytest.importorskip("qdrant_client")

from haystack import Pipeline, component
from haystack.utils import Secret
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from haystack_integrations.components.retrievers.neo4j import Neo4jQdrantRetriever
from tests.conftest import PASSWORD, URI

CHUNK, ARTICLE = "HaystackTestChunk", "HaystackTestArticle"
COLLECTION = "chunks"


@component
class FakeTextEmbedder:
    """'germany' -> x axis, anything else -> z axis."""

    @component.output_types(embedding=list[float])
    def run(self, text: str):
        return {"embedding": [1.0, 0.0, 0.0] if "germany" in text.lower() else [0.0, 0.0, 1.0]}


def _retriever(**params) -> Neo4jQdrantRetriever:
    defaults = {
        "url": URI,
        "qdrant_path": "/unused",
        "collection_name": COLLECTION,
        "id_property_neo4j": "id",
        "id_property_external": "neo4j_id",
    }
    return Neo4jQdrantRetriever(**{**defaults, **params})


# ---------------------------------------------------------------------------------------------------- unit (no DB)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"url": ""}, "url is required"),
        ({"collection_name": ""}, "collection_name is required"),
        ({"id_property_neo4j": ""}, "id_property_neo4j is required"),
        ({"qdrant_path": None}, "exactly one of qdrant_url"),
        ({"qdrant_url": "http://localhost:6333"}, "exactly one of qdrant_url"),
        ({"retrieval_query": "  "}, "must not be empty"),
        ({"retrieval_query": "RETURN node.text AS text", "return_properties": ["text"]}, "either retrieval_query"),
        ({"top_k": 0}, "positive integer"),
        ({"text_field": ""}, "text_field"),
        ({"text_embedder": object()}, "text_embedder"),
    ],
)
def test_validation(params, message):
    with pytest.raises(ValueError, match=message):
        _retriever(**params)


def test_creation_does_not_connect():
    retriever = _retriever(url="bolt://unreachable.invalid:7687")
    assert retriever._retriever is None


def test_needs_embedding_or_query_with_embedder():
    with pytest.raises(ValueError, match="query_embedding"):
        _retriever().run(query="no embedder configured")


def test_round_trip_keeps_secrets_as_env_vars(monkeypatch):
    monkeypatch.setenv("QDRANT_API_KEY", "qdrant-secret")
    monkeypatch.setenv("HAYSTACK_DESERIALIZATION_ALLOWLIST", __name__)  # FakeTextEmbedder lives here
    retriever = Neo4jQdrantRetriever(
        url=URI,
        qdrant_url="http://localhost:6333",
        collection_name=COLLECTION,
        id_property_neo4j="id",
        using="dense",
        node_label="Chunk",
        retrieval_query="RETURN node.text AS text, score",
        text_embedder=FakeTextEmbedder(),
        top_k=3,
        cypher_version="25",
    )
    data = retriever.to_dict()

    assert "qdrant-secret" not in str(data)
    assert data["init_parameters"]["qdrant_api_key"] == {
        "type": "env_var",
        "env_vars": ["QDRANT_API_KEY"],
        "strict": False,
    }
    restored = Neo4jQdrantRetriever.from_dict(data)
    assert restored.to_dict() == data  # and `data` itself was not modified
    assert restored.qdrant_api_key.resolve_value() == "qdrant-secret"


def test_sockets():
    pipeline = Pipeline()
    pipeline.add_component("retriever", _retriever())
    assert set(pipeline.inputs()["retriever"]) == {"query", "query_embedding", "top_k"}
    assert set(pipeline.outputs()["retriever"]) == {"documents"}


# ---------------------------------------------------------------------------------------------------- with Neo4j


@pytest.fixture
def graph(neo4j_client):
    """3 chunks in Neo4j (2 belong to articles) and their vectors in a local Qdrant."""
    neo4j_client.execute_write(
        f"""
        CREATE (a:{ARTICLE} {{title: 'AI in Germany'}})-[:HAS_CHUNK]->(:{CHUNK} {{id: 'c1', text: 'Aleph Alpha'}}),
               (b:{ARTICLE} {{title: 'AI in France'}})-[:HAS_CHUNK]->(:{CHUNK} {{id: 'c2', text: 'Mistral'}}),
               (:{CHUNK} {{id: 'c3', text: 'no article', embedding: [0.1, 0.2, 0.3]}})
        """
    )
    yield
    neo4j_client.execute_write(f"MATCH (n) WHERE n:{CHUNK} OR n:{ARTICLE} DETACH DELETE n")


@pytest.fixture
def qdrant_path(tmp_path, graph):
    path = str(tmp_path / "qdrant")
    client = QdrantClient(path=path)
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=3, distance=Distance.COSINE))
    client.upsert(
        COLLECTION,
        points=[
            PointStruct(id=1, vector=[1.0, 0.0, 0.0], payload={"neo4j_id": "c1"}),
            PointStruct(id=2, vector=[0.0, 0.0, 1.0], payload={"neo4j_id": "c2"}),
            PointStruct(id=3, vector=[0.7, 0.0, 0.7], payload={"neo4j_id": "c3"}),
            PointStruct(id=4, vector=[0.9, 0.1, 0.0], payload={"neo4j_id": "not-in-neo4j"}),
        ],
    )
    client.close()  # local mode allows one client at a time
    return path


@pytest.fixture
def make_retriever(client_config, qdrant_path):
    created = []

    def _make(**params) -> Neo4jQdrantRetriever:
        defaults = {
            "url": URI,
            "username": Secret.from_token("neo4j"),
            "password": Secret.from_token(PASSWORD),
            "qdrant_path": qdrant_path,
            "collection_name": COLLECTION,
            "id_property_neo4j": "id",
            "id_property_external": "neo4j_id",
            "node_label": CHUNK,
        }
        retriever = Neo4jQdrantRetriever(**{**defaults, **params})
        created.append(retriever)
        return retriever

    yield _make
    for retriever in created:
        retriever.close()


@pytest.mark.neo4j
def test_returns_matching_nodes_best_first(make_retriever):
    documents = make_retriever(top_k=3).run(query_embedding=[1.0, 0.0, 0.0])["documents"]

    # Qdrant's top 3 are c1, the point whose node doesn't exist (skipped) and c3
    assert [d.content for d in documents] == ["Aleph Alpha", "no article"]
    assert documents[0].score == pytest.approx(1.0)
    assert documents[0].meta == {"id": "c1"}  # node properties (neo4j-graphrag returns just the node here)
    assert "embedding" not in documents[1].meta  # vectors are dropped from meta


@pytest.mark.neo4j
def test_return_properties(make_retriever):
    documents = make_retriever(return_properties=["text"]).run(query_embedding=[1.0, 0.0, 0.0], top_k=1)["documents"]
    assert documents[0].content == "Aleph Alpha"
    assert set(documents[0].meta) == {"labels", "element_id", "id"}


@pytest.mark.neo4j
def test_retrieval_query_adds_graph_context(make_retriever):
    retriever = make_retriever(
        retrieval_query=f"""
            MATCH (node)<-[:HAS_CHUNK]-(article:{ARTICLE})
            RETURN node.text AS text, article.title AS title, score
        """
    )
    documents = retriever.run(query_embedding=[0.0, 0.0, 1.0], top_k=2)["documents"]

    # c3 has no article, so the traversal drops it
    assert [(d.content, d.meta["title"]) for d in documents] == [("Mistral", "AI in France")]


@pytest.mark.neo4j
def test_text_embedder_in_saved_pipeline(make_retriever, monkeypatch):
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", PASSWORD)
    retriever = make_retriever(
        username=Secret.from_env_var("NEO4J_USERNAME"),
        password=Secret.from_env_var("NEO4J_PASSWORD"),
        text_embedder=FakeTextEmbedder(),
        top_k=1,
    )
    pipeline = Pipeline()
    pipeline.add_component("retriever", retriever)

    # FakeTextEmbedder lives in this test module, which Haystack 3's deserialization allowlist doesn't trust
    loaded = Pipeline.loads(pipeline.dumps(), allowed_modules=[__name__])
    documents = loaded.run({"retriever": {"query": "AI companies in Germany"}})["retriever"]["documents"]
    loaded.get_component("retriever").close()

    assert [d.content for d in documents] == ["Aleph Alpha"]


@pytest.mark.neo4j
def test_point_id_is_used_without_payload_field(make_retriever, neo4j_client):
    # id_property_external missing from the payload: neo4j-graphrag falls back to the Qdrant point id
    neo4j_client.execute_write(f"MATCH (c:{CHUNK} {{id: 'c1'}}) SET c.point_id = 1")
    retriever = make_retriever(id_property_neo4j="point_id", id_property_external="missing")
    documents = retriever.run(query_embedding=[1.0, 0.0, 0.0], top_k=1)["documents"]
    assert [d.content for d in documents] == ["Aleph Alpha"]
