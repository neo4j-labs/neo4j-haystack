# Examples

Start with the tour notebook for a quick look at everything, then open the notebook for the component you
need. Each runs on its own.

| Notebook | Components | Use it when |
| --- | --- | --- |
| **[all_components.ipynb](all_components.ipynb)** | All of the below, one example each | **Start here**: a short tour of every component in one notebook |
| [document_store.ipynb](document_store.ipynb) | `Neo4jDocumentStore`, `Neo4jEmbeddingRetriever` | You want Neo4j as a Haystack document store: index files, filter, retrieve, RAG |
| [cypher_components.ipynb](cypher_components.ipynb) | `Neo4jQueryWriter`, `Neo4jDynamicDocumentRetriever`, `Neo4jQueryReader` | You want your own graph and Cypher: parent/child RAG, graph facts per result, Text2Cypher |
| [graphrag_retriever.ipynb](graphrag_retriever.ipynb) | `Neo4jGraphRAGRetriever` | You already have a graph with vector / full-text indexes (vector, hybrid, graph traversal, agent tools) |
| [neo4j_agent_memory.ipynb](neo4j_agent_memory.ipynb) | `Neo4jMemoryStore`, `Neo4jMemoryRetriever`, `Neo4jMemoryWriter`, memory tools | A chatbot or agent should remember conversations, preferences and past tasks |

## Before you start

- **Neo4j 5.13 or later.** A local one: `docker run -d -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/<your-password> neo4j:5-community`
  (Neo4j Browser at http://localhost:7474). `graphrag_retriever.ipynb` uses the public, read-only demo database
  instead: `neo4j+s://demo.neo4jlabs.com`, database `companies` (both set in the notebook).
- **Credentials in a `.env` file** in this folder, read by every notebook:

  ```
  NEO4J_URI=bolt://localhost:7687
  NEO4J_USERNAME=neo4j
  NEO4J_PASSWORD=...
  NEO4J_DATABASE=neo4j       # optional
  OPENAI_API_KEY=...         # for the RAG / agent sections
  DEMO_NEO4J_USERNAME=...    # graphrag_retriever.ipynb: the demo database (database `companies`)
  DEMO_NEO4J_PASSWORD=...
  ```

  Notebooks never contain credentials: they read them from `.env` or ask for them. Install cells use the PyPI
  package; from a clone, use the commented `pip install -e ..` line instead.

- Each notebook installs what it needs in its first cell. The embedding model is
  `sentence-transformers/all-MiniLM-L6-v2`, downloaded on first use.

The notebooks write example data under their own labels (`TourDoc` / `TourCompany`, `DuneChunk`, `DuneParent` /
`DuneChild`) and clean only
those up. Still, run them against a database you can experiment with, not production data. Downloaded text goes to
`data/` (git-ignored).

## Coming from the community `neo4j-haystack` examples

| Old example | Now in |
| --- | --- |
| `indexing_pipeline.py`, `rag_pipeline.py` | `document_store.ipynb` (its Game of Thrones dataset link is dead; the notebook uses `dune.txt`) |
| `rag_pipeline_cypher.py` | `cypher_components.ipynb`, section 2 |
| `rag-parent-child/indexing-pipeline.py`, `rag-pipeline.py` | `cypher_components.ipynb`, sections 1 and 2 |

See [../MIGRATION.md](../MIGRATION.md) for the code changes.
