"""
Shared fixtures. Nothing here is autouse: a test gets a fixture only by asking for it.

- Document store and Cypher components: ``client_config``, ``neo4j_client``, ``doc_store``, ``documents``...
- Memory retriever/writer unit tests: ``memory_store`` (no network; plug in ``memory_fakes.fake_client``).

Tests that use ``client_config`` (directly or through ``doc_store``) need a local Neo4j 5 and are skipped without one:
    docker run -d --name neo4j-mem -p 7687:7687 -e NEO4J_AUTH=neo4j/testpassword neo4j:5-community
Override the target with NEO4J_DOCSTORE_TEST_URI / NEO4J_DOCSTORE_TEST_PASSWORD. The tests only touch nodes with the
``HaystackTest*`` labels (and the vector indexes they create), but point them at a throwaway database.
"""

import os

import neo4j
import pytest
from haystack import Document

from haystack_integrations.document_stores.neo4j import Neo4jClient, Neo4jClientConfig, Neo4jDocumentStore

URI = os.environ.get("NEO4J_DOCSTORE_TEST_URI", "bolt://localhost:7687")
PASSWORD = os.environ.get("NEO4J_DOCSTORE_TEST_PASSWORD", "testpassword")
LABEL = "HaystackTestDocument"
INDEX = "haystack-test-embeddings"


@pytest.fixture(scope="session")
def neo4j_available() -> bool:
    try:
        with neo4j.GraphDatabase.driver(URI, auth=("neo4j", PASSWORD)) as driver:
            driver.verify_connectivity()
        return True
    except Exception:
        return False


@pytest.fixture
def neo4j_env(monkeypatch):
    """Credentials in env vars, so the default Secrets resolve and stores rebuilt by from_dict / YAML connect."""
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", PASSWORD)
    monkeypatch.delenv("NEO4J_DATABASE", raising=False)


@pytest.fixture
def client_config(neo4j_available, neo4j_env) -> Neo4jClientConfig:
    if not neo4j_available:
        pytest.skip(f"No Neo4j at {URI}; see tests/conftest.py.")
    return Neo4jClientConfig(url=URI)


@pytest.fixture
def neo4j_client(client_config) -> Neo4jClient:
    client = Neo4jClient(client_config)
    yield client
    client.close_driver()


@pytest.fixture
def doc_store_factory(client_config):
    """Build stores on the test label/index; drops the index and the label's nodes afterwards."""
    stores = []

    def _factory(**params) -> Neo4jDocumentStore:
        defaults = {"client_config": client_config, "node_label": LABEL, "index": INDEX, "embedding_dim": 3}
        store = Neo4jDocumentStore(**{**defaults, **params})
        store.delete_all_documents()
        stores.append(store)
        return store

    yield _factory

    for store in stores:
        store.delete_index()


@pytest.fixture
def doc_store(doc_store_factory) -> Neo4jDocumentStore:
    return doc_store_factory()


@pytest.fixture
def documents() -> list[Document]:
    """
    9 documents: per i in 0..2 one from 2020 and one from 2021 (both with embeddings) and one without year/embedding.
    2020 embeddings point along x, 2021 along z.
    """
    docs = []
    for i in range(3):
        docs.append(
            Document(
                content=f"A Foo Document {i}",
                meta={"name": f"name_{i}", "year": 2020, "month": "01", "numbers": [2, 4]},
                embedding=[1.0, 0.1 * i, 0.0],
            )
        )
        docs.append(
            Document(
                content=f"A Bar Document {i}",
                meta={"name": f"name_{i}", "year": 2021, "month": "02", "numbers": [-2, -4]},
                embedding=[0.0, 0.1 * i, 1.0],
            )
        )
        docs.append(
            Document(
                content=f"Document {i} without embeddings",
                meta={"name": f"name_{i}", "no_embedding": True, "month": "03"},
            )
        )
    return docs


@pytest.fixture
def stored_documents(doc_store, documents) -> list[Document]:
    """``documents`` written to ``doc_store``."""
    doc_store.write_documents(documents)
    return documents


@pytest.fixture
def memory_store(monkeypatch):
    """A Neo4jMemoryStore that never connects: plug a mocked client in with ``memory_fakes.attach``."""
    pytest.importorskip("neo4j_agent_memory")
    from haystack_integrations.memory_stores.neo4j import Neo4jMemoryStore

    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "super-secret-password")
    store = Neo4jMemoryStore()
    yield store
    store._runner.stop()
