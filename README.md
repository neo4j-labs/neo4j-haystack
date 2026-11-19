# haystack-neo4j

> This is an experimental Neo4j Labs project and not part of Neo4j's supported product lineup. See the [Neo4j Labs disclaimer](./LABS_DISCLAIMER.txt).

The [Neo4j](https://neo4j.com/) integration for [Haystack](https://haystack.deepset.ai/) 3: one package for
retrieval from existing Neo4j graphs, document storage, and agent memory. Install only the parts you need.

## Components

| Component | Import from | Extra | Status |
| --- | --- | --- | --- |
| `Neo4jGraphRAGRetriever` | `haystack_integrations.components.retrievers.neo4j` | `graphrag` | Available |
| `Neo4jQdrantRetriever` (vectors in Qdrant, nodes in Neo4j) | `haystack_integrations.components.retrievers.neo4j` | `qdrant` | Available |
| `Neo4jDocumentStore`, `Neo4jEmbeddingRetriever`, `Neo4jDynamicDocumentRetriever` | `haystack_integrations.document_stores.neo4j`, `...components.retrievers.neo4j` | none (core) | Available, ported from the community [`neo4j-haystack`](https://github.com/prosto/neo4j-haystack) |
| `Neo4jQueryReader`, `Neo4jQueryWriter` (any Cypher) | `haystack_integrations.components.connectors.neo4j` | none (core) | Available, ported from the community `neo4j-haystack` |
| `Neo4jMemoryStore`, `Neo4jMemoryRetriever`, `Neo4jMemoryWriter` (agent memory) | `haystack_integrations.memory_stores.neo4j`, `...components.retrievers.neo4j`, `...components.writers.neo4j` | `memory` | Available, built on [`neo4j-agent-memory`](https://pypi.org/project/neo4j-agent-memory/) |
| `Neo4jMemoryRetrieverTool`, `Neo4jMemoryWriterTool` (agent memory as tools) | `haystack_integrations.tools.neo4j` | `memory` | Available |

Every component lives under the `haystack_integrations` namespace, so pipelines that use them save to YAML and load
back with Haystack's default settings.

## Installation

```bash
pip install haystack-neo4j                   # core: haystack-ai + the neo4j driver
pip install "haystack-neo4j[graphrag]"       # + neo4j-graphrag, for Neo4jGraphRAGRetriever
pip install "haystack-neo4j[qdrant]"         # + neo4j-graphrag and qdrant-client, for Neo4jQdrantRetriever
pip install "haystack-neo4j[memory]"         # + neo4j-agent-memory, for the agent memory components
pip install "haystack-neo4j[memory-gliner]"  # memory, plus local GLiNER entity extraction
pip install "haystack-neo4j[all]"            # every optional feature
pip install -e ".[all]"                      # from a clone
```

The package doesn't pick an embedding model for you. Install the Haystack text embedder that matches your index,
for example:

```bash
pip install sentence-transformers-haystack   # local models such as all-MiniLM-L6-v2
# or use haystack's built-in OpenAITextEmbedder / AzureOpenAITextEmbedder
```

## GraphRAG retriever

`Neo4jGraphRAGRetriever` searches an **existing** Neo4j graph and its existing indexes, using Neo4j's official
[`neo4j-graphrag`](https://github.com/neo4j/neo4j-graphrag-python) retrievers. It never writes to the database.
One component covers four search types:

| `search_type` | neo4j-graphrag retriever | What it does |
| --- | --- | --- |
| `vector` | `VectorRetriever` | Vector similarity search on an existing vector index |
| `vector_cypher` | `VectorCypherRetriever` | Vector search, then a graph traversal given by your `retrieval_query` |
| `hybrid` | `HybridRetriever` | Vector + full-text search |
| `hybrid_cypher` | `HybridCypherRetriever` | Hybrid search, then a graph traversal given by your `retrieval_query` |

It works in a `Pipeline` and as a tool for an `Agent` (via `ComponentTool`). Without the `graphrag` extra,
creating it raises an error that names the install command.

### Usage

```python
import os
from haystack_integrations.components.embedders.sentence_transformers import SentenceTransformersTextEmbedder
from haystack_integrations.components.retrievers.neo4j import Neo4jGraphRAGRetriever

os.environ.setdefault("NEO4J_USERNAME", "companies")
os.environ.setdefault("NEO4J_PASSWORD", "companies")

retriever = Neo4jGraphRAGRetriever(
    url="neo4j+s://demo.neo4jlabs.com",
    database="companies",
    search_type="hybrid_cypher",
    vector_index_name="news_sbert",
    fulltext_index_name="news_fulltext",
    retrieval_query="""
        WITH node AS chunk, score
        MATCH (article:Article)-[:HAS_CHUNK]->(chunk)
        OPTIONAL MATCH (article)-[:MENTIONS]->(org:Organization)
        RETURN chunk.text AS text, article.id AS article_id, article.title AS title,
               collect(DISTINCT org.name)[..5] AS companies, score
        ORDER BY score DESC
    """,
    text_embedder=SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2"),
    cypher_version="25",   # the demo DB defaults to Cypher 5
)

for doc in retriever.run(query="Who is investing in electric vehicles?")["documents"]:
    print(doc.score, doc.meta["title"], doc.meta["companies"])

retriever.close()
```

### Parameters

| Parameter | Default | Notes |
| --- | --- | --- |
| `url` | required | e.g. `bolt://localhost:7687` |
| `username`, `password` | `Secret.from_env_var("NEO4J_USERNAME" / "NEO4J_PASSWORD")` | Stored as env-var references, never plain text |
| `database` | `None` | Neo4j database name |
| `search_type` | `"vector"` | `vector`, `vector_cypher`, `hybrid`, `hybrid_cypher` |
| `vector_index_name` | required | Existing vector index |
| `fulltext_index_name` | `None` | Required for `hybrid*`, rejected otherwise |
| `retrieval_query` | `None` | Required for `*_cypher`, rejected otherwise. Starts from `node` and `score` |
| `return_properties` | `None` | Only for `vector` / `hybrid` |
| `text_field` | `"text"` | Node property or query column that becomes `Document.content` |
| `text_embedder` | `None` | Any Haystack text embedder. Optional if you pass `query_embedding` to `run()` |
| `top_k` | `5` | |
| `cypher_version` | `None` | e.g. `"25"`: prefixes this component's queries with `CYPHER 25` |

`run(query, query_embedding=None, top_k=None, query_params=None)` returns `{"documents": [...]}`.

- `query_params` fill in parameters in your `retrieval_query` (e.g. `$since`). Only for `*_cypher`.
- `retrieval_query` is configuration only and is never a `run()` input. That way, an LLM calling the component
  as a tool can't run arbitrary Cypher.

### Documents

- `vector` / `hybrid`: `content` is `node[text_field]`. `meta` holds the other node properties plus `labels` and
  `element_id`. Embedding vectors (lists of numbers) are removed.
- `vector_cypher` / `hybrid_cypher`: `content` is the `text_field` column. `meta` holds the other columns.
- `score` is the similarity score. Neo4j temporal values become ISO strings, so `meta` is JSON-safe.

### As an agent tool

```python
from haystack.tools import ComponentTool

tool = ComponentTool(
    component=retriever,
    name="news_graph_search",
    description="Search news articles with companies and competitors from the knowledge graph.",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What to search for"}},
        "required": ["query"],
    },
)
```

### Serialization

Pipelines that contain the retriever save to YAML (`pipeline.dumps()`) and load back with `Pipeline.loads()`.
No extra configuration is needed, because the component is under the `haystack_integrations` namespace. The
YAML contains only env-var names for credentials.

## Qdrant + Neo4j retriever

`Neo4jQdrantRetriever` searches a **Qdrant** collection and returns the matching **Neo4j** nodes, optionally with
graph context from a `retrieval_query`. Use it when your embeddings live in Qdrant and your knowledge graph in Neo4j.
It wraps neo4j-graphrag's
[`QdrantNeo4jRetriever`](https://github.com/neo4j/neo4j-graphrag-python).

```python
from haystack_integrations.components.embedders.sentence_transformers import SentenceTransformersTextEmbedder
from haystack_integrations.components.retrievers.neo4j import Neo4jQdrantRetriever

retriever = Neo4jQdrantRetriever(
    url="bolt://localhost:7687",          # Neo4j; credentials from NEO4J_USERNAME / NEO4J_PASSWORD
    qdrant_url="http://localhost:6333",   # or qdrant_path="..." for local Qdrant; API key from QDRANT_API_KEY
    collection_name="chunks",
    id_property_external="neo4j_id",      # payload field in Qdrant that holds the node id
    id_property_neo4j="id",               # node property in Neo4j it matches
    node_label="Chunk",
    retrieval_query="""
        MATCH (node)<-[:HAS_CHUNK]-(article:Article)
        RETURN node.text AS text, article.title AS title, score
    """,
    text_embedder=SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2"),
)
documents = retriever.run(query="Which companies are investing in AI?")["documents"]
```

- The score is Qdrant's. Qdrant matches whose node isn't in Neo4j are left out.
- Without `retrieval_query`, each Document holds the node's properties (vectors dropped); `text_field` picks the
  content. `return_properties` limits which properties come back.
- `run()` takes `query` (embedded with `text_embedder`) or `query_embedding`, and `top_k`.
- It saves to YAML like the other components; Secrets are stored as env-var names only.

## Document store and Cypher components

Ported to Haystack 3 from the community [`neo4j-haystack`](https://github.com/prosto/neo4j-haystack) package by
Sergey Bondarenco (MIT; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). They need only the core install and
Neo4j 5.13 or later.

| Component | What it does |
| --- | --- |
| `Neo4jDocumentStore` | Stores Documents as nodes (`id`, `content`, embedding and every meta key as node properties), creates a vector index, supports Haystack filters |
| `Neo4jEmbeddingRetriever` | Vector search over the store, with filters applied to the results |
| `Neo4jDynamicDocumentRetriever` | Runs your Cypher and turns each row (a node or the columns) into a Document |
| `Neo4jQueryReader` | Runs any read Cypher, returns `records` / `first_record` (or `error_message`, e.g. for LLM self-correction loops) |
| `Neo4jQueryWriter` | Runs any write Cypher; parameters may be `Document`, `ChatMessage` or dataclasses |

```python
from haystack import Document
from haystack_integrations.components.connectors.neo4j import Neo4jQueryReader
from haystack_integrations.components.retrievers.neo4j import Neo4jEmbeddingRetriever
from haystack_integrations.document_stores.neo4j import Neo4jClientConfig, Neo4jDocumentStore

# Credentials come from NEO4J_USERNAME / NEO4J_PASSWORD (or pass Secret objects).
document_store = Neo4jDocumentStore(url="bolt://localhost:7687", embedding_dim=384)
document_store.write_documents([Document(content="...", meta={"year": 2024}, embedding=[...])])

retriever = Neo4jEmbeddingRetriever(document_store=document_store, top_k=5)
docs = retriever.run(
    query_embedding=[...], filters={"field": "meta.year", "operator": ">=", "value": 2020}
)["documents"]

reader = Neo4jQueryReader(client_config=Neo4jClientConfig(url="bolt://localhost:7687"), runtime_parameters=["year"])
rows = reader.run(query="MATCH (d:Document) WHERE d.year = $year RETURN d.content AS content", year=2024)["records"]
```

`runtime_parameters` turns query parameter names into input sockets, so other components can feed them in a pipeline.

### Coming from `neo4j-haystack`?

Imports, credentials (`Secret`s), some filter results and score values changed. See
[MIGRATION.md](MIGRATION.md) for the full list with before/after examples.

The store passes Haystack's own `DocumentStoreBaseTests`. Not yet implemented: Haystack's optional extended methods
(`delete_by_filter`, `update_by_filter`, `count_documents_by_filter`, ...) and async methods; use
`delete_all_documents(filters=...)` and `count_documents_with_filter(...)` instead.

## Agent memory

Neo4j-backed **short-term, long-term and reasoning memory** around any chat generator, built on
[`neo4j-agent-memory`](https://neo4j.com/labs/agent-memory/). Two components share one store:

```
 query, session_id
        │
        ▼
 ┌──────────────────────┐ messages ┌─────────────────────┐ replies ┌───────────────────┐
 │ Neo4jMemoryRetriever │─────────▶│ OpenAIChatGenerator │────────▶│ Neo4jMemoryWriter │
 └──────────────────────┘          │ (or any generator)  │         └───────────────────┘
            └────────────── Neo4jMemoryStore (one shared connection) ────────┘
```

| Memory | `Neo4jMemoryRetriever` returns | `Neo4jMemoryWriter` stores |
| --- | --- | --- |
| **Short-term** | The session's most recent messages | The query and the answer, as messages in the session |
| **Long-term** | Relevant preferences, entities and facts | Entities and relations under the extraction policy; preferences and facts you pass in |
| **Reasoning** | Similar past tasks with the tools they used, including failed ones and why they failed | A trace per turn, failed turns included: task, tool-call steps and errors, outcome, success, failure reason |

### Quick start

```python
from haystack import Pipeline
from haystack.components.generators.chat import OpenAIChatGenerator

from haystack_integrations.components.retrievers.neo4j import Neo4jMemoryRetriever
from haystack_integrations.components.writers.neo4j import Neo4jMemoryWriter
from haystack_integrations.memory_stores.neo4j import ExtractionPolicy, Neo4jMemoryStore

store = Neo4jMemoryStore()  # NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD; OPENAI_API_KEY for extraction/embeddings

pipe = Pipeline()
pipe.add_component("reader", Neo4jMemoryRetriever(store, system_prompt="You are a research assistant."))
pipe.add_component("llm", OpenAIChatGenerator(model="gpt-5.4-mini"))
pipe.add_component("writer", Neo4jMemoryWriter(store, extraction_policy=ExtractionPolicy(user="review")))
pipe.connect("reader.messages", "llm.messages")
pipe.connect("llm.replies", "writer.replies")

query = "I focus on German AI companies. Which ones should I look at?"
pipe.run({"query": query, "session_id": "session-1"})
```

Both components need `query` and `session_id`. Passing them at the top level, as above, sends each value to every
component with an input of that name, so the reader and the writer both get them. To see what a pipeline needs, call
`pipe.inputs()`; a missing one fails before anything runs, with
`ValueError: Missing mandatory input 'session_id' for component 'reader'`.

The same pipeline works with `await pipe.run_async(...)`, in scripts, servers and Jupyter: all memory calls run on one
background event loop owned by the store.

Explicit long-term writes go only to the writer, so address each component by name:

```python
pipe.run({
    "reader": {"query": query, "session_id": "s1"},
    "writer": {
        "query": query, "session_id": "s1",
        "preferences": [{"category": "region", "preference": "Focus on companies in Germany"}],
        "facts": [{"subject": "Pravesh", "predicate": "works_at", "object": "Northwind Capital"}],
    },
})
```

Use one form or the other in a call. If you mix them (`{"query": ..., "session_id": ..., "writer": {...}}`),
Haystack only logs "Inputs ['writer'] were not matched" and the writer's extra inputs are dropped.

### Backends: your Neo4j (bolt) or NAMS

The store is configured like the library's `MemoryClient`, with the same `MemorySettings` (or a dict of the same
shape), and talks to memory in one of the two ways the library supports:

```python
from neo4j_agent_memory import MemorySettings, NamsConfig

# bolt (default): your own Neo4j database. Connection from NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE
store = Neo4jMemoryStore()

# nams: the hosted Neo4j Agent Memory Service; memory appears in your NAMS workspace. API key from NAMS_API_KEY
store = Neo4jMemoryStore(MemorySettings(backend="nams", nams=NamsConfig(workspace_id="ws-123")))
session_id = store.create_session(user_id="pravesh")  # NAMS assigns conversation ids
```

| | `bolt` | `nams` |
| --- | --- | --- |
| Settings | `settings["neo4j"]` (`uri`, `username`, `database`); password via `password=Secret` | `settings["nams"]` (`workspace_id`, `endpoint`, `timeout`…); API key via `nams_api_key=Secret` |
| Session ids | Any string | From `store.create_session()` |
| Entity extraction | Your `ExtractionPolicy` | NAMS extracts server-side in the background; the policy is ignored |
| Preferences, facts, relations | Yes | Not stored: skipped with a warning (NAMS has no endpoints for them), so the same pipeline runs on both backends |
| Reasoning | Full traces; similar tasks are recalled | Steps and tool calls are stored per conversation; no similar-task recall |
| Retriever reads | History, preferences, entities, facts, traces | History and entities |

Don't point `bolt` at the database behind a NAMS workspace: the two use different schemas and indexes.

### Save memory directly

The writer saves all three memories after each chat turn. To save one kind of memory yourself (to import chat
history, seed preferences, or record a task that ran outside a pipeline), call the store:

```python
from haystack.dataclasses import ChatMessage, ToolCall

# Short-term: messages in a session (entities extracted under an ExtractionPolicy)
store.add_messages("session-1", [
    ChatMessage.from_user("I'm Pravesh from Northwind Capital."),
    ChatMessage.from_assistant("Nice to meet you, Pravesh."),
])

# Long-term: preferences, facts and entities, shared across sessions
store.add_preference("region", "Focus on companies in Germany")
store.add_fact("Pravesh", "works_at", "Northwind Capital")
store.add_entity("Northwind Capital", "ORGANIZATION", description="Venture capital firm")

# Reasoning: a task with its tool calls and outcome (failed tasks are saved too)
call = ToolCall(tool_name="search_companies", arguments={"country": "DE"}, id="call-1")
store.add_trace("session-1", "Find German AI companies", [
    ChatMessage.from_assistant(tool_calls=[call]),
    ChatMessage.from_tool('[{"name": "Aleph Alpha", "type": "ORGANIZATION"}]', origin=call),
    ChatMessage.from_assistant("Look at Aleph Alpha."),
])
```

| Method | Memory | Returns |
| --- | --- | --- |
| `add_messages(session_id, messages, extraction_policy=, mentions=, user_id=)` | Short-term | `{"messages_written", "entities"}` |
| `add_preference(category, preference, context=, confidence=, user_id=)` | Long-term | preference id |
| `add_fact(subject, predicate, obj, confidence=)` | Long-term | fact id |
| `add_entity(name, entity_type, description=, aliases=, attributes=)` | Long-term | `{"id", "name", "type", "resolution", "matched"}` |
| `add_trace(session_id, task, messages, success=, user_id=)` | Reasoning | trace id |

These methods always raise on invalid input or a failed write, also with `strict=False`. The retriever reads what
they save in the same way as what the writer saves.

### Who decides what becomes an entity

Automatic extraction sometimes turns descriptions into entities ("European AI companies" as an
`ORGANIZATION`, "advertising" as an `OBJECT`). `ExtractionPolicy` sets the mode separately for the user's message
and the assistant's answer:

| Mode | What is linked | Who decides |
| --- | --- | --- |
| `auto` | Entities and relations from the extractor (no preferences) | The extractor |
| `review` | Extracted entities that pass `min_confidence` and your `reviewer`; relations between kept entities; extracted preferences (`save_preferences`) | The extractor proposes, the policy approves |
| `explicit` | Only the entities in the writer's `mentions` input (`{"name", "type"}` or `{"id"}`) | You |
| `tool_results` (assistant only, default) | Objects with `name` and `type` in the turn's JSON tool results | The tools |
| `skip` | Nothing | Nobody |

Defaults: `user="auto"`, `assistant="tool_results"`. A custom `reviewer` is saved by import path; to load a saved
pipeline that uses one, its module must be on Haystack's deserialization allowlist
(`HAYSTACK_DESERIALIZATION_ALLOWLIST`).

The extractor itself is set on the store, in the library's `ExtractionConfig`: which extractor (`"llm"`, the default
here because it needs no model download; `"pipeline"`, spaCy then GLiNER then LLM; `"gliner"`, `"spacy"`, `"none"`)
and which entity types it looks for:

```python
from neo4j_agent_memory import ExtractionConfig, MemorySettings

store = Neo4jMemoryStore(MemorySettings(extraction=ExtractionConfig(extractor_type="llm", entity_types=["PERSON", "ORGANIZATION"])))
```

`ExtractionPolicy` then decides, per message, whether and how those results are saved.

### Memory as agent tools

Instead of reading and writing memory around every turn, let an `Agent` decide, as with Haystack's Mem0 tools:

```python
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack_integrations.tools.neo4j import Neo4jMemoryRetrieverTool, Neo4jMemoryWriterTool

agent = Agent(
    chat_generator=OpenAIChatGenerator(model="gpt-5.4-mini"),
    tools=[Neo4jMemoryRetrieverTool(memory_store=store), Neo4jMemoryWriterTool(memory_store=store)],
    system_prompt="Call retrieve_memories at the start of each turn; call store_memory for durable preferences and facts.",
    state_schema={"session_id": {"type": str}, "user_id": {"type": str}},
)
agent.run(messages=[ChatMessage.from_user("I only want B2B companies from now on.")], session_id=session_id, user_id="pravesh")
```

| Tool | The model passes | Does |
| --- | --- | --- |
| `retrieve_memories` | `query` (optional) | With a query: relevant preferences, entities, facts and past tasks. Without: the session's recent messages and the user's preferences |
| `store_memory` | `memory_type` (`preference` / `fact` / `entity`) and its fields | Saves it; tells the model if something was missing or the backend can't store it (NAMS: preferences, facts) |

`session_id` and `user_id` come from the agent's state (`inputs_from_state`), never from the model. Both tools save to
YAML with the agent.

### Retriever outputs and writer inputs

| `Neo4jMemoryRetriever` output | Content |
| --- | --- |
| `messages` | System prompt, a memory system message (only when something was recalled), history, then the query. Connect to a chat generator. |
| `history` | Short-term messages only |
| `context` | Rendered long-term and reasoning recall, for your own prompt template; empty if nothing was found |
| `memories` | `{"preferences", "entities", "facts", "traces"}` with ids and similarity scores |

| `Neo4jMemoryWriter` input | Use |
| --- | --- |
| `query`, `session_id` | Required |
| `replies` | From a chat generator |
| `messages` | A full transcript, e.g. an `Agent`'s `messages`. Only what follows the last user message is written, so injected history is not saved twice |
| `user_id` | Scopes conversations to a user |
| `preferences`, `facts`, `mentions` | Explicit long-term writes; invalid items raise `ValueError` |
| `success` | Outcome for the reasoning trace. Default: `True` when there is an answer and no tool error. Pass a real signal (user feedback, an evaluator) in production |

### Tools and reasoning

Haystack 3 runs tools inside an `Agent`. To record tool calls, use the `Agent` as a plain pipeline component and
send its transcript to the writer:

```python
pipe.add_component("agent", Agent(chat_generator=OpenAIChatGenerator(model="gpt-5.4-mini"), tools=my_tools))
pipe.connect("reader.messages", "agent.messages")
pipe.connect("agent.messages", "writer.messages")
```

`record_reasoning` is `"always"` (default), `"with_tools"` or `"never"`.

Every turn gets a trace, failed ones included, so you can see what went wrong:

| `error_kind` | When |
| --- | --- |
| `tool_error` | A tool returned an error, or a tool call got no result. The tool call keeps its error text. |
| `no_answer` | The turn ended without an answer with text |
| `marked_failed` | You passed `success=False` |

The trace also stores `tool_calls` and `tool_errors` counts. The retriever recalls failed traces too
(`RecallConfig.include_failed_traces`, default `True`), with their `error_kind` and tool errors in `memories["traces"]`,
and lists them in `context` under "Similar past tasks that failed", so the model can avoid repeating the issue. Set
`include_failed_traces=False` to recall only successful tasks.

If a component before the writer raises (for example the LLM call fails), the pipeline stops and the writer doesn't
run. To record that turn too, call the writer yourself: `writer.run(query=query, session_id=session_id, success=False)`
stores the query and a `no_answer` trace.

### Configuration

- `Neo4jMemoryStore(settings, *, uri, username, password, nams_api_key, embedder, extractor, strict)`, like
  `MemoryClient(settings, embedder=, extractor=)`. `settings` is a `MemorySettings` or a dict with its sections
  (`backend`, `neo4j`, `nams`, `embedding`, `llm`, `extraction`, `resolution`, `memory`, `search`, `schema_config`,
  `geocoding`, `enrichment`); only what you set is kept and saved. Anything it leaves unset comes from the `Secret`
  parameters and the environment (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, `NAMS_API_KEY`,
  `NAMS_WORKSPACE_ID`), then the library's defaults (which also read `NAM_*` variables). Hosted and shared accounts
  (such as Aura) often may only use their own database: set `settings["neo4j"]["database"]` or `NEO4J_DATABASE`.
- Secrets never go in `settings`: a saved store would contain them, so saving it raises an error that names the
  `Secret` parameter to use. `embedder` and `extractor` objects (e.g. a Vertex AI embedder) work, but a store with
  them can't be saved to YAML; use provider strings in `settings` (`"embedding": "openai/text-embedding-3-small"`)
  for saveable pipelines.
- `RecallConfig`: what the retriever reads (`read_short_term`, `read_long_term`, `read_reasoning`), limits and
  similarity thresholds (defaults 0.3 preferences, 0.4 entities and facts, 0.5 traces), `include_trace_tools`,
  `include_failed_traces`, and the Jinja2 `template` for `context`.
- Pipelines save to YAML with env-var names only. After `Pipeline.loads`, the retriever and writer share one store
  and connection.

### Errors, privacy and deletion

With `strict=False` (default), memory never breaks a pipeline: if Neo4j is unreachable the retriever returns the
system prompt and query only, and a failed write is logged and reports what was written. With `strict=True`,
errors raise.

Memory stores messages, entities, preferences, facts, and tool arguments and results in traces.
`store.delete_session(session_id)` deletes a session's conversation; long-term memory extracted from it is kept by
design. `store.find_potential_duplicates()` lists entity pairs the resolver flagged.

Limitations: tool durations are not recorded; a step's `thought` is often empty with OpenAI models. Each retriever
run costs one embedding call (the store embeds identical texts once and shares the result across the four memory
searches) and five Neo4j queries plus one per recalled trace.

## Troubleshooting

- **`PydanticSchemaGenerationError ... pandas.core.frame.DataFrame` on import**: the old Haystack 1.x package
  (`farm-haystack`) is installed next to Haystack 3 and both provide the `haystack` module. Run
  `pip uninstall farm-haystack` and reinstall `haystack-ai`.
- **`runtime_parameters can't be named ['query']`**: `query` and `parameters` are already inputs of the Cypher
  components' `run()`. Rename the Cypher parameter, or pass it inside `parameters`.

## Development

```bash
pip install -e ".[test]"
pytest -m "not integration"                  # unit tests, no network

pip install -e ".[integration]"
pytest -m integration                        # uses the public demo DB neo4j+s://demo.neo4jlabs.com

docker run -d -p 7687:7687 -e NEO4J_AUTH=neo4j/testpassword neo4j:5-community
pytest -m neo4j                              # agent memory + document store against a local Neo4j; no API key needed
```

Tests mirror the source layout:

```
tests/
  conftest.py              shared fixtures; tests that need a local Neo4j are skipped without one
  common/                  Neo4j client config, filter -> Cypher conversion
  components/              one file per component: GraphRAG, embedding, dynamic and memory retrievers,
                           memory writer, query reader/writer
  document_stores/         Neo4jDocumentStore (incl. Haystack's DocumentStore test suite)
  memory_stores/           Neo4jMemoryStore unit tests, and end-to-end memory tests (local Neo4j, NAMS)
  tools/                   agent memory tools
```

```bash
pytest tests/components/test_query_writer.py # one component

pip install -e ".[lint]"
ruff check . && ruff format --check .        # lint and formatting (ruff format . to fix)
```

Examples: [`examples/graphrag_retriever.ipynb`](examples/graphrag_retriever.ipynb) (RAG pipeline and agent) and
[`examples/neo4j_agent_memory.ipynb`](examples/neo4j_agent_memory.ipynb) (all three memories on bolt or NAMS: a chat
pipeline, tools and reasoning, saving directly through the store, and memory as agent tools).

## License

MIT