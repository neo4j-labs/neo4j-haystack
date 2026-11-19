# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Tests for Neo4jDocumentStore.

Ported from the community neo4j-haystack package (tests/neo4j_haystack/document_stores: test_ds_protocol.py,
test_ds_extended.py, test_ds_filters.py), plus Haystack's own DocumentStoreBaseTests. Tests marked ``neo4j`` need a
local Neo4j (see tests/conftest.py) and are skipped without one.
"""

import random
from unittest import mock

import pytest
from haystack import Document
from haystack.document_stores.errors import DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.testing.document_store import DocumentStoreBaseTests
from haystack.utils import Secret
from neo4j import basic_auth

from haystack_integrations.document_stores.neo4j import Neo4jClient, Neo4jClientConfig, Neo4jDocumentStore
from tests.conftest import INDEX, LABEL, PASSWORD, URI

# ---------------------------------------------------------------------------------------------------- Haystack suite


@pytest.mark.neo4j
class TestHaystackDocumentStoreProtocol(DocumentStoreBaseTests):
    """Haystack's DocumentStore test suite: write / count / delete and every filter operator."""

    @pytest.fixture
    def document_store(self, doc_store_factory):
        return doc_store_factory(embedding_dim=768)

    def assert_documents_are_equal(self, received, expected):
        # Neo4j returns nodes in no particular order and stores vectors as float32.
        received = sorted(received, key=lambda d: d.id)
        expected = sorted(expected, key=lambda d: d.id)
        assert [d.id for d in received] == [d.id for d in expected]
        for got, want in zip(received, expected, strict=True):
            assert got.content == want.content
            assert got.meta == want.meta
            if want.embedding is None:
                assert got.embedding is None
            else:
                assert got.embedding == pytest.approx(want.embedding, rel=1e-6)

    def test_write_documents(self, document_store):
        # Haystack leaves the default-policy behaviour to each store: ours overwrites.
        assert document_store.write_documents([Document(id="1", content="first")]) == 1
        assert document_store.write_documents([Document(id="1", content="second")]) == 1
        assert [d.content for d in document_store.filter_documents()] == ["second"]


# ---------------------------------------------------------------------------------------------------- unit (no DB)


@pytest.fixture
def offline_client(neo4j_env):
    """A client whose connection check and index creation are mocked out."""
    client = Neo4jClient(Neo4jClientConfig(url="bolt://localhost:7687"))
    with (
        mock.patch.object(Neo4jClient, "verify_connectivity") as verify,
        mock.patch.object(Neo4jClient, "create_index_if_missing"),
    ):
        yield client, verify
    client.close_driver()


def test_document_store_connection_parameters(neo4j_env):
    skip_db_interactions = {"create_index_if_missing": False, "verify_connectivity": False, "recreate_index": False}
    connection = {
        "url": "bolt://db:7687",
        "username": Secret.from_env_var("NEO4J_USERNAME"),
        "password": Secret.from_env_var("NEO4J_PASSWORD"),
        "database": "database",
    }

    store = Neo4jDocumentStore(**connection, **skip_db_interactions)
    assert store.client_config.url == "bolt://db:7687"
    assert store.client_config.database == "database"

    client_config = Neo4jClientConfig(**connection)
    store = Neo4jDocumentStore(client_config=client_config, **skip_db_interactions)
    assert store.client_config is client_config


def test_document_store_to_dict(offline_client):
    client, verify = offline_client
    store = Neo4jDocumentStore(
        neo4j_client=client,
        index="document-embeddings",
        node_label="Document",
        embedding_dim=384,
        embedding_field="embedding",
        similarity="cosine",
        progress_bar=False,
        create_index_if_missing=False,
        recreate_index=False,
        write_batch_size=111,
        verify_connectivity=True,
    )
    data = store.to_dict()

    assert data == {
        "type": "haystack_integrations.document_stores.neo4j.document_store.Neo4jDocumentStore",
        "init_parameters": {
            "index": "document-embeddings",
            "node_label": "Document",
            "embedding_dim": 384,
            "embedding_field": "embedding",
            "similarity": "cosine",
            "progress_bar": False,
            "create_index_if_missing": False,
            "recreate_index": False,
            "write_batch_size": 111,
            "verify_connectivity": True,
            "client_config": client._config.to_dict(),
        },
    }
    verify.assert_called_once()


def test_document_store_from_dict(offline_client):
    client, verify = offline_client
    data = {
        "type": "haystack_integrations.document_stores.neo4j.document_store.Neo4jDocumentStore",
        "init_parameters": {
            "index": "document-embeddings",
            "node_label": "Document",
            "embedding_dim": 384,
            "embedding_field": "embedding",
            "similarity": "cosine",
            "progress_bar": False,
            "create_index_if_missing": False,
            "recreate_index": False,
            "write_batch_size": 111,
            "client_config": client._config.to_dict(),
        },
    }
    original = str(data)

    store = Neo4jDocumentStore.from_dict(data)

    assert str(data) == original  # input not modified
    assert store.client_config.url == "bolt://localhost:7687"
    assert store.index == "document-embeddings"
    assert store.node_label == "Document"
    assert store.embedding_dim == 384
    assert store.embedding_field == "embedding"
    assert store.similarity == "cosine"
    assert store.progress_bar is False
    assert store.create_index_if_missing is False
    assert store.recreate_index is False
    assert store.write_batch_size == 111
    verify.assert_called_once()


def test_unknown_similarity_is_rejected(neo4j_env):
    with pytest.raises(ValueError, match="dot_product"):
        Neo4jDocumentStore(similarity="dot_product", verify_connectivity=False)


# ------------------------------------------------------------------------------------------------- write / duplicates


@pytest.mark.neo4j
def test_write_documents(doc_store, documents):
    assert doc_store.write_documents(documents) == 9

    docs = doc_store.filter_documents()
    assert len(docs) == len(documents)
    assert all(isinstance(doc, Document) for doc in docs)
    assert {doc.id for doc in docs} == {doc.id for doc in documents}


@pytest.mark.neo4j
def test_write_empty_list(doc_store):
    assert doc_store.write_documents([]) == 0


@pytest.mark.neo4j
def test_write_rejects_non_documents(doc_store):
    with pytest.raises(ValueError, match="expects a list of Documents"):
        doc_store.write_documents(["not a document"])


@pytest.mark.neo4j
def test_write_with_duplicate_doc_ids(doc_store):
    duplicate_documents = [
        Document(content="Doc1", meta={"key1": "value1"}),
        Document(content="Doc1", meta={"key1": "value1"}),
    ]
    doc_store.write_documents(duplicate_documents, policy=DuplicatePolicy.SKIP)
    results = doc_store.filter_documents()

    assert len(results) == 1
    assert results[0] == duplicate_documents[0]
    with pytest.raises(DuplicateDocumentError):
        doc_store.write_documents(duplicate_documents, policy=DuplicatePolicy.FAIL)


def _updated(documents: list[Document]) -> list[Document]:
    return [Document(id=d.id, content=d.content, meta={**d.meta, "name": "Updated"}) for d in documents]


@pytest.mark.neo4j
def test_duplicate_documents_skip(doc_store, stored_documents):
    doc_store.write_documents(_updated(stored_documents), policy=DuplicatePolicy.SKIP)
    assert all(doc.meta["name"] != "Updated" for doc in doc_store.filter_documents())


@pytest.mark.neo4j
def test_duplicate_documents_overwrite(doc_store, stored_documents):
    doc_store.write_documents(_updated(stored_documents), policy=DuplicatePolicy.OVERWRITE)
    assert all(doc.meta["name"] == "Updated" for doc in doc_store.filter_documents())


@pytest.mark.neo4j
def test_duplicate_documents_fail(doc_store, stored_documents):
    with pytest.raises(DuplicateDocumentError):
        doc_store.write_documents(_updated(stored_documents), policy=DuplicatePolicy.FAIL)


@pytest.mark.neo4j
def test_write_document_meta(doc_store):
    doc_store.write_documents(
        [
            Document.from_dict({"content": "dict_without_meta", "id": "1"}),
            Document.from_dict({"content": "dict_with_meta", "meta_field": "test2", "id": "2"}),
            Document(content="document_object_without_meta", id="3"),
            Document(content="document_object_with_meta", meta={"meta_field": "test4"}, id="4"),
        ]
    )
    docs = sorted(
        doc_store.filter_documents(filters={"field": "id", "operator": "in", "value": ["1", "2", "3", "4"]}),
        key=lambda d: d.id,
    )
    doc1, doc2, doc3, doc4 = docs

    assert not doc1.meta
    assert doc2.meta["meta_field"] == "test2"
    assert not doc3.meta
    assert doc4.meta["meta_field"] == "test4"


@pytest.mark.neo4j
def test_nested_meta_is_flattened(doc_store):
    doc_store.write_documents([Document(id="1", content="x", meta={"a": {"b": 1}})])
    assert doc_store.filter_documents({"field": "meta.a.b", "operator": "==", "value": 1})[0].meta == {"a.b": 1}


@pytest.mark.neo4j
def test_list_of_mixed_values_is_skipped(doc_store, caplog):
    doc_store.write_documents([Document(id="1", content="x", meta={"mixed": [1, "a"], "ok": [1, 2]})])
    assert doc_store.get_document_by_id("1").meta == {"ok": [1, 2]}

    # e.g. DocumentSplitter's `_split_overlap` (a list of dicts) on every chunk: one warning, not one per chunk
    caplog.clear()
    overlap = [{"doc_id": "a", "range": (0, 5)}]
    doc_store.write_documents([Document(content=f"c{i}", meta={"_split_overlap": overlap}) for i in range(5)])
    assert len([r for r in caplog.records if "_split_overlap" in r.getMessage()]) == 1


@pytest.mark.neo4j
def test_embedding_and_lists_mixing_ints_and_floats(doc_store):
    # The community package dropped these as "mixed types" (only a warning): the document lost its embedding.
    np = pytest.importorskip("numpy")
    doc_store.write_documents(
        [
            Document(id="1", content="x", embedding=[1.0, 0, 0.0], meta={"mixed": [1, 2.5], "ints": [1, 2]}),
            Document(id="2", content="y", embedding=list(np.array([0.0, 1.0, 0.0], dtype=np.float32))),
        ]
    )
    doc = doc_store.get_document_by_id("1")
    assert doc.embedding == [1.0, 0.0, 0.0]
    assert doc.meta == {"mixed": [1.0, 2.5], "ints": [1, 2]}
    assert doc_store.get_document_by_id("2").embedding == [0.0, 1.0, 0.0]
    assert doc_store.query_by_embedding([1.0, 0.0, 0.0], top_k=1)[0].id == "1"

    doc_store.update_embeddings([Document(id="2", content="y", embedding=[0, 0, 1])])  # ints only
    assert doc_store.get_document_by_id("2").embedding == [0.0, 0.0, 1.0]


@pytest.mark.neo4j
def test_get_all_documents_large_quantities(doc_store):
    docs_to_write = [
        Document(content=f"text_{i}", meta={"name": f"name_{i}"}, embedding=[random.random() for _ in range(3)])  # noqa: S311
        for i in range(1000)
    ]
    assert doc_store.write_documents(docs_to_write) == 1000  # 10 batches of write_batch_size=100
    assert len(doc_store.filter_documents()) == len(docs_to_write)


# ---------------------------------------------------------------------------------------------------- read / count


@pytest.mark.neo4j
def test_count_documents(doc_store, stored_documents):
    assert doc_store.count_documents() == len(stored_documents)


@pytest.mark.neo4j
def test_get_all_documents_generator(doc_store, stored_documents):
    assert len(list(doc_store.get_all_documents_generator(batch_size=2))) == 9


@pytest.mark.neo4j
def test_get_all_documents_without_embeddings(doc_store, stored_documents):
    assert all(doc.embedding is None for doc in doc_store.get_all_documents_generator(return_embedding=False))


@pytest.mark.neo4j
def test_get_document_by_id(doc_store, stored_documents):
    doc = doc_store.get_document_by_id(stored_documents[0].id)
    assert doc.id == stored_documents[0].id
    assert doc.content == stored_documents[0].content
    assert doc_store.get_document_by_id("missing") is None


@pytest.mark.neo4j
def test_get_documents_by_id(doc_store, stored_documents):
    ids = [doc.id for doc in stored_documents]
    assert {doc.id for doc in doc_store.get_documents_by_id(ids, batch_size=2)} == set(ids)


@pytest.mark.neo4j
def test_count_documents_with_filter(doc_store, stored_documents):
    assert doc_store.count_documents_with_filter() == len(stored_documents)
    assert doc_store.count_documents_with_filter({"field": "year", "operator": "in", "value": [2020]}) == 3
    assert doc_store.count_documents_with_filter({"field": "month", "operator": "==", "value": "02"}) == 3


@pytest.mark.neo4j
def test_get_embedding_count(doc_store, stored_documents):
    """Only the 2020 and 2021 documents have embeddings."""
    assert doc_store.count_documents_with_filter({"field": "embedding", "operator": "exists", "value": True}) == 6


# ---------------------------------------------------------------------------------------------------- filters


@pytest.mark.neo4j
def test_filter_documents_duplicate_text_value(doc_store):
    doc_store.write_documents(
        [
            Document(content="duplicated", meta={"meta_field": "0"}),
            Document(content="duplicated", meta={"meta_field": "1", "name": "file.txt"}),
            Document(content="Doc2", meta={"name": "file_2.txt"}),
        ]
    )

    documents = doc_store.filter_documents(filters={"field": "meta_field", "operator": "in", "value": ["1"]})
    assert len(documents) == 1
    assert documents[0].content == "duplicated"
    assert documents[0].meta["name"] == "file.txt"

    documents = doc_store.filter_documents(filters={"field": "meta_field", "operator": "in", "value": ["0"]})
    assert len(documents) == 1
    assert documents[0].content == "duplicated"
    assert documents[0].meta.get("name") is None

    documents = doc_store.filter_documents(filters={"field": "name", "operator": "==", "value": "file_2.txt"})
    assert len(documents) == 1
    assert documents[0].content == "Doc2"
    assert documents[0].meta.get("meta_field") is None


@pytest.mark.neo4j
def test_filter_documents_with_correct_filters(doc_store, stored_documents):
    assert len(doc_store.filter_documents(filters={"field": "year", "operator": "in", "value": [2020]})) == 3
    assert len(doc_store.filter_documents(filters={"field": "year", "operator": "in", "value": [2020, 2021]})) == 6


@pytest.mark.neo4j
def test_filter_documents_with_incorrect_filter_name(doc_store, stored_documents):
    filters = {"field": "non_existing_meta_field", "operator": "in", "value": ["whatever"]}
    assert doc_store.filter_documents(filters=filters) == []


@pytest.mark.neo4j
def test_filter_documents_with_incorrect_filter_value(doc_store, stored_documents):
    assert doc_store.filter_documents(filters={"field": "year", "operator": "==", "value": "nope"}) == []


@pytest.mark.neo4j
def test_meta_prefix_and_plain_field_names(doc_store, stored_documents):
    assert len(doc_store.filter_documents({"field": "year", "operator": "==", "value": 2020})) == 3
    assert len(doc_store.filter_documents({"field": "meta.year", "operator": "==", "value": 2020})) == 3


@pytest.mark.neo4j
def test_eq_filters(doc_store, stored_documents):
    assert len(doc_store.filter_documents(filters={"field": "year", "operator": "==", "value": 2020})) == 3


@pytest.mark.neo4j
def test_ne_filters(doc_store, stored_documents):
    # changed: documents without "year" count as "not equal" (Haystack rule); the community package returned 3
    assert len(doc_store.filter_documents(filters={"field": "year", "operator": "!=", "value": 2020})) == 6


@pytest.mark.neo4j
def test_in_filters(doc_store, stored_documents):
    filters = {"field": "year", "operator": "in", "value": [2020, 2021, "n.a."]}
    assert len(doc_store.filter_documents(filters=filters)) == 6


@pytest.mark.neo4j
def test_in_filters_on_list_property(doc_store, stored_documents):
    # a list property matches when any element is in the filter value
    assert len(doc_store.filter_documents({"field": "meta.numbers", "operator": "in", "value": [4]})) == 3


@pytest.mark.neo4j
def test_not_in_filters(doc_store, stored_documents):
    # changed: documents without "year" are included (Haystack rule); the community package returned 3 and 0
    filters = {"field": "year", "operator": "not in", "value": [2020, 2026]}
    assert len(doc_store.filter_documents(filters=filters)) == 6

    filters = {"field": "year", "operator": "not in", "value": [2020, 2021]}
    assert len(doc_store.filter_documents(filters=filters)) == 3


@pytest.mark.neo4j
def test_comparison_filters(doc_store, stored_documents):
    assert len(doc_store.filter_documents(filters={"field": "year", "operator": ">", "value": 2020})) == 3
    assert len(doc_store.filter_documents(filters={"field": "year", "operator": ">=", "value": 2020})) == 6
    assert len(doc_store.filter_documents(filters={"field": "year", "operator": "<", "value": 2021})) == 3
    assert len(doc_store.filter_documents(filters={"field": "year", "operator": "<=", "value": 2021})) == 6


@pytest.mark.neo4j
def test_compound_filters(doc_store, stored_documents):
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "year", "operator": ">=", "value": 2020},
            {"field": "year", "operator": "<=", "value": 2021},
        ],
    }
    assert len(doc_store.filter_documents(filters=filters)) == 6


@pytest.mark.neo4j
def test_nested_condition_filters(doc_store, stored_documents):
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "year", "operator": ">=", "value": 2020},
            {"field": "year", "operator": "<=", "value": 2021},
            {
                "operator": "OR",
                "conditions": [
                    {"field": "name", "operator": "in", "value": ["name_0", "name_1"]},
                    {"field": "numbers", "operator": "<", "value": 5.0},  # list property: never matches
                ],
            },
        ],
    }
    assert len(doc_store.filter_documents(filters=filters)) == 4

    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "year", "operator": ">=", "value": 2020},
            {"field": "year", "operator": "<=", "value": 2021},
            {
                "operator": "OR",
                "conditions": [
                    {"field": "name", "operator": "in", "value": ["name_0", "name_1"]},
                    {
                        "operator": "AND",
                        "conditions": [
                            {"field": "name", "operator": "==", "value": "name_2"},
                            {"operator": "NOT", "conditions": [{"field": "month", "operator": "==", "value": "01"}]},
                        ],
                    },
                ],
            },
        ],
    }
    assert len(doc_store.filter_documents(filters=filters)) == 5


# ---------------------------------------------------------------------------------------------------- delete


@pytest.mark.neo4j
def test_delete_documents(doc_store, stored_documents):
    docs_to_delete = doc_store.filter_documents(filters={"field": "year", "operator": "==", "value": 2020})
    doc_store.delete_documents(document_ids=[doc.id for doc in docs_to_delete])
    assert doc_store.count_documents() == 6


@pytest.mark.neo4j
def test_delete_all_documents(doc_store, stored_documents):
    doc_store.delete_all_documents()
    assert doc_store.count_documents() == 0


@pytest.mark.neo4j
def test_delete_documents_with_filters(doc_store, stored_documents):
    doc_store.delete_all_documents(filters={"field": "year", "operator": "in", "value": [2020, 2021]})
    assert doc_store.count_documents() == 3


@pytest.mark.neo4j
def test_delete_documents_by_id(doc_store, stored_documents):
    docs_to_delete = doc_store.filter_documents(filters={"field": "year", "operator": "==", "value": 2020})
    doc_store.delete_all_documents(document_ids=[doc.id for doc in docs_to_delete])
    assert doc_store.count_documents() == 6


@pytest.mark.neo4j
def test_delete_documents_by_id_with_filters(doc_store, stored_documents):
    docs_to_delete = doc_store.filter_documents(filters={"field": "year", "operator": "==", "value": 2020})
    # only 1 of the 3 ids also matches the filter
    doc_store.delete_all_documents(
        document_ids=[doc.id for doc in docs_to_delete], filters={"field": "name", "operator": "==", "value": "name_0"}
    )
    assert doc_store.count_documents() == 8


# ---------------------------------------------------------------------------------------------------- index


@pytest.mark.neo4j
def test_delete_index(doc_store, stored_documents):
    assert doc_store.count_documents() == len(stored_documents)

    doc_store.delete_index()
    assert doc_store.count_documents() == 0
    assert doc_store.neo4j_client.retrieve_vector_index(INDEX, LABEL, "embedding") is None


@pytest.mark.neo4j
def test_delete_index_does_not_raise_if_not_exists(doc_store_factory):
    store = doc_store_factory(index="haystack-test-missing", create_index_if_missing=False)
    store.delete_index()


@pytest.mark.neo4j
def test_index_is_created_with_settings(doc_store_factory):
    store = doc_store_factory(embedding_dim=5, similarity="l2", recreate_index=True)
    info = store.neo4j_client.retrieve_vector_index(INDEX, LABEL, "embedding")
    assert (info.dimensions, info.similarity_function.lower()) == (5, "euclidean")


# ---------------------------------------------------------------------------------------------------- embeddings / meta


@pytest.mark.neo4j
def test_update_embeddings(doc_store):
    docs = [Document(id=str(i), content=f"doc {i}") for i in range(3)]
    doc_store.write_documents(docs)  # no embeddings at this point
    assert all(not doc.embedding for doc in doc_store.filter_documents())

    doc_store.update_embeddings([Document(id=d.id, content=d.content, embedding=[0.5, 0.5, 0.5]) for d in docs])
    assert all(doc.embedding == pytest.approx([0.5, 0.5, 0.5]) for doc in doc_store.filter_documents())


@pytest.mark.neo4j
def test_query_embeddings(doc_store, stored_documents):
    documents = doc_store.query_by_embedding([1.0, 0.0, 0.0], top_k=3)
    assert len(documents) == 3
    assert [doc.meta["year"] for doc in documents] == [2020, 2020, 2020]
    assert all(0 <= doc.score <= 1 for doc in documents)
    assert documents[0].embedding is None

    # filters run on the vector-search results: fetch more candidates so 2021 documents are among them
    documents = doc_store.query_by_embedding(
        [1.0, 0.0, 0.0], top_k=2, filters={"field": "meta.year", "operator": "==", "value": 2021}, expand_top_k=6
    )
    assert [doc.meta["year"] for doc in documents] == [2021, 2021]


@pytest.mark.neo4j
def test_query_embeddings_scores(doc_store, stored_documents):
    # Neo4j's score is already in [0, 1] ((1 + cos) / 2) and is not scaled a second time
    best = doc_store.query_by_embedding([1.0, 0.0, 0.0], top_k=1)[0]
    assert best.score == pytest.approx(1.0, abs=0.01)
    raw = doc_store.query_by_embedding([0.0, 1.0, 0.0], top_k=9, scale_score=False)
    assert all(-1 <= doc.score <= 1 for doc in raw)


@pytest.mark.neo4j
def test_custom_embedding_field(doc_store_factory):
    store = doc_store_factory(embedding_field="vector", index="haystack-test-vector")
    store.write_documents([Document(id="1", content="x", embedding=[1.0, 0.0, 0.0])])

    doc = store.filter_documents()[0]
    assert doc.embedding == pytest.approx([1.0, 0.0, 0.0])
    assert "vector" not in doc.meta
    assert store.query_by_embedding([1.0, 0.0, 0.0], top_k=1)[0].id == "1"


@pytest.mark.neo4j
def test_update_meta(doc_store, stored_documents):
    doc = stored_documents[0]
    doc_store.update_document_meta(doc.id, meta={"year": 2099, "month": "12"})
    doc = doc_store.get_document_by_id(doc.id)
    assert doc.meta["year"] == 2099
    assert doc.meta["month"] == "12"


# ---------------------------------------------------------------------------------------------------- serialization


@pytest.mark.neo4j
def test_store_round_trip(doc_store):
    data = doc_store.to_dict()
    assert data["init_parameters"]["client_config"]["init_parameters"]["password"]["type"] == "env_var"
    assert Neo4jDocumentStore.from_dict(data).to_dict() == data


# ---------------------------------------------------------------------------------------------------- issue #6
# https://github.com/prosto/neo4j-haystack/issues/6: auth tokens instead of username/password (e.g. AWS Neptune IAM).


@pytest.mark.neo4j
@pytest.mark.parametrize("where", ["config", "driver_config"])
def test_custom_auth_object(where, client_config, monkeypatch):
    # No username/password anywhere: only the auth object.
    monkeypatch.delenv("NEO4J_USERNAME")
    monkeypatch.delenv("NEO4J_PASSWORD")
    auth = basic_auth("neo4j", PASSWORD)  # stands in for e.g. a SigV4 auth token
    driver_config = {"connection_timeout": 60, "max_connection_lifetime": 3600}
    if where == "config":
        config = Neo4jClientConfig(url=URI, auth=auth, driver_config=driver_config)
    else:
        config = Neo4jClientConfig(url=URI, driver_config={**driver_config, "auth": auth})

    # Same call as in the issue; the community package failed with "got multiple values for keyword argument 'auth'"
    store = Neo4jDocumentStore(
        url=None, username=None, password=None, client_config=config, node_label=LABEL, index=INDEX, embedding_dim=3
    )
    try:
        store.write_documents([Document(id="auth", content="x")])
        assert store.get_document_by_id("auth").content == "x"
    finally:
        store.delete_index()
