# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Tests for Neo4jEmbeddingRetriever.

Ported from the community neo4j-haystack package (tests/neo4j_haystack/components/test_neo4j_retriever.py). The old
tests embedded movie descriptions with sentence-transformers; here hand-made 3-d vectors keep the same checks offline.
Tests marked ``neo4j`` need a local Neo4j (see tests/conftest.py).
"""

from unittest import mock

import pytest
from haystack import Pipeline

from haystack_integrations.components.retrievers.neo4j import Neo4jEmbeddingRetriever
from haystack_integrations.document_stores.neo4j import Neo4jDocumentStore

# ---------------------------------------------------------------------------------------------------- unit (no DB)


def test_retriever_to_dict():
    doc_store = mock.create_autospec(Neo4jDocumentStore)
    doc_store.to_dict.return_value = {"ds": "yes"}

    retriever = Neo4jEmbeddingRetriever(
        document_store=doc_store,
        filters={"field": "num", "operator": ">", "value": 10},
        top_k=11,
        scale_score=False,
        return_embedding=True,
        expand_top_k=50,
    )

    assert retriever.to_dict() == {
        "type": "haystack_integrations.components.retrievers.neo4j.embedding_retriever.Neo4jEmbeddingRetriever",
        "init_parameters": {
            "document_store": {"ds": "yes"},
            "filters": {"field": "num", "operator": ">", "value": 10},
            "top_k": 11,
            "scale_score": False,
            "return_embedding": True,
            "expand_top_k": 50,
        },
    }


@mock.patch.object(Neo4jDocumentStore, "from_dict")
def test_retriever_from_dict(from_dict_mock):
    data = {
        "type": "haystack_integrations.components.retrievers.neo4j.embedding_retriever.Neo4jEmbeddingRetriever",
        "init_parameters": {
            "document_store": {"ds": "yes"},
            "filters": {"field": "num", "operator": ">", "value": 10},
            "top_k": 11,
            "scale_score": False,
            "return_embedding": True,
        },
    }
    doc_store = mock.create_autospec(Neo4jDocumentStore)
    from_dict_mock.return_value = doc_store

    retriever = Neo4jEmbeddingRetriever.from_dict(data)

    assert data["init_parameters"]["document_store"] == {"ds": "yes"}  # input not modified
    assert retriever._document_store == doc_store
    assert retriever._filters == {"field": "num", "operator": ">", "value": 10}
    assert retriever._top_k == 11
    assert retriever._scale_score is False
    assert retriever._return_embedding is True


def test_retriever_requires_neo4j_document_store():
    with pytest.raises(ValueError, match="Neo4jDocumentStore"):
        Neo4jEmbeddingRetriever(document_store=mock.Mock())


def test_run_arguments_override_init_values():
    doc_store = mock.create_autospec(Neo4jDocumentStore)
    doc_store.query_by_embedding.return_value = []
    retriever = Neo4jEmbeddingRetriever(
        document_store=doc_store, filters={"field": "a", "operator": "==", "value": 1}, top_k=3
    )

    retriever.run(query_embedding=[0.1], scale_score=False, return_embedding=True)
    doc_store.query_by_embedding.assert_called_with(
        query_embedding=[0.1],
        filters={"field": "a", "operator": "==", "value": 1},
        top_k=3,
        scale_score=False,  # False at run time is respected (the community package fell back to the init value)
        return_embedding=True,
        expand_top_k=None,
    )


# ---------------------------------------------------------------------------------------------------- with Neo4j


@pytest.mark.neo4j
def test_retrieve_documents(doc_store, stored_documents):
    retriever = Neo4jEmbeddingRetriever(document_store=doc_store)

    documents = retriever.run(query_embedding=[1.0, 0.0, 0.0], top_k=5)["documents"]

    assert len(documents) == 5
    assert "A Foo Document 0" in [doc.content for doc in documents]
    assert documents[0].score == pytest.approx(1.0, abs=0.01)  # Neo4j's score, not scaled twice


@pytest.mark.neo4j
def test_retrieve_documents_with_filters(doc_store, stored_documents):
    retriever = Neo4jEmbeddingRetriever(document_store=doc_store)

    documents = retriever.run(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
        filters={"field": "meta.month", "operator": "==", "value": "01"},
    )["documents"]

    assert len(documents) == 3
    assert all(doc.meta["year"] == 2020 for doc in documents)


@pytest.mark.neo4j
def test_filters_still_return_top_k_when_the_nearest_nodes_dont_match(doc_store, stored_documents):
    # The 2020 documents are nearest to [1, 0, 0]. With post-filtering on only the top_k nearest nodes (the community
    # package), a filter for 2021 returned nothing; now more candidates are fetched first.
    retriever = Neo4jEmbeddingRetriever(document_store=doc_store, top_k=2)
    filters = {"field": "meta.year", "operator": "==", "value": 2021}
    assert [d.meta["year"] for d in retriever.run(query_embedding=[1.0, 0.0, 0.0], filters=filters)["documents"]] == [
        2021,
        2021,
    ]
    # an explicit expand_top_k is used as given
    assert retriever.run(query_embedding=[1.0, 0.0, 0.0], filters=filters, expand_top_k=2)["documents"] == []


@pytest.mark.neo4j
def test_retrieve_raw_scores_and_embeddings(doc_store, stored_documents):
    retriever = Neo4jEmbeddingRetriever(document_store=doc_store, top_k=10)

    documents = retriever.run(
        query_embedding=[1.0, 0.0, 0.0],
        filters={"field": "meta.year", "operator": "==", "value": 2021},
        scale_score=False,
        return_embedding=True,
    )["documents"]

    assert len(documents) == 3
    assert all(doc.embedding is not None for doc in documents)
    # raw cosine of orthogonal vectors; the vector index is approximate, hence the tolerance
    assert documents[0].score == pytest.approx(0.0, abs=0.01)


@pytest.mark.neo4j
def test_retriever_in_saved_pipeline(doc_store, stored_documents):
    pipeline = Pipeline()
    pipeline.add_component("retriever", Neo4jEmbeddingRetriever(document_store=doc_store, top_k=1))

    loaded = Pipeline.loads(pipeline.dumps())
    result = loaded.run({"retriever": {"query_embedding": [0.0, 0.0, 1.0]}})

    assert result["retriever"]["documents"][0].meta["year"] == 2021
