# Examples

One notebook per use case. Pick the one for the component you need; each runs on its own.

| Notebook | Components | Use it when |
| --- | --- | --- |
| [document_store.ipynb](document_store.ipynb) | `Neo4jDocumentStore`, `Neo4jEmbeddingRetriever` | You want Neo4j as a Haystack document store: index files, filter, retrieve, RAG |
| [cypher_components.ipynb](cypher_components.ipynb) | `Neo4jQueryWriter`, `Neo4jDynamicDocumentRetriever`, `Neo4jQueryReader` | You want your own graph and Cypher: parent/child RAG, graph facts per result, Text2Cypher |
| [graphrag_retriever.ipynb](graphrag_retriever.ipynb) | `Neo4jGraphRAGRetriever` | You already have a graph with vector / full-text indexes (vector, hybrid, graph traversal, agent tools) |
| [qdrant_retriever.ipynb](qdrant_retriever.ipynb) | `Neo4jQdrantRetriever` | Your embeddings are in Qdrant and your graph is in Neo4j |
| [neo4j_agent_memory.ipynb](neo4j_agent_memory.ipynb) | `Neo4jMemoryStore`, `Neo4jMemoryRetriever`, `Neo4jMemoryWriter`, memory tools | A chatbot or agent should remember conversations, preferences and past tasks |

## Before you start

- **Neo4j 5.13 or later.** A local one: `docker run -d -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:5-community`
  (Neo4j Browser at http://localhost:7474). `graphrag_retriever.ipynb` uses the public demo database instead.
- **Credentials in a `.env` file** in this folder, read by every notebook:

  ```
  NEO4J_URI=bolt://localhost:7687
  NEO4J_USERNAME=neo4j
  NEO4J_PASSWORD=...
  NEO4J_DATABASE=neo4j       # optional
  OPENAI_API_KEY=...         # for the RAG / agent sections
  ```

- Each notebook installs what it needs from this clone in its first cell (`%pip install -e ..`). The embedding model
  is `sentence-transformers/all-MiniLM-L6-v2`, downloaded on first use.

The notebooks write example data under their own labels (`DuneChunk`, `DuneParent` / `DuneChild`,
`NewsChunk` / `NewsArticle` / `NewsCompany`) and clean only those up. Still, run them against a database you can
experiment with, not production data. Downloaded text and the local Qdrant folder go to `data/` (git-ignored).

## Coming from the community `neo4j-haystack` examples

| Old example | Now in |
| --- | --- |
| `indexing_pipeline.py`, `rag_pipeline.py` | `document_store.ipynb` (its Game of Thrones dataset link is dead; the notebook uses `dune.txt`) |
| `rag_pipeline_cypher.py` | `cypher_components.ipynb`, section 2 |
| `rag-parent-child/indexing-pipeline.py`, `rag-pipeline.py` | `cypher_components.ipynb`, sections 1 and 2 |

See [../MIGRATION.md](../MIGRATION.md) for the code changes.
