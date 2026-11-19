# Migrating from `neo4j-haystack`

The document store and Cypher components of `haystack-neo4j` are a port of the community
[`neo4j-haystack`](https://github.com/prosto/neo4j-haystack) package (v2.2.1, by Sergey Bondarenco, MIT) to
Haystack 3. This page lists what changed, so code written for `neo4j-haystack` keeps working, and search results
don't change unnoticed.

## 1. Install and imports

```bash
pip uninstall neo4j-haystack
pip install haystack-neo4j
```

| `neo4j-haystack` | `haystack-neo4j` |
| --- | --- |
| `from neo4j_haystack import Neo4jDocumentStore` | `from haystack_integrations.document_stores.neo4j import Neo4jDocumentStore` |
| `from neo4j_haystack import Neo4jClientConfig` | `from haystack_integrations.document_stores.neo4j import Neo4jClientConfig` (also exported by `...components.connectors.neo4j`) |
| `from neo4j_haystack import Neo4jEmbeddingRetriever, Neo4jDynamicDocumentRetriever` | `from haystack_integrations.components.retrievers.neo4j import ...` |
| `from neo4j_haystack.components import Neo4jQueryReader, Neo4jQueryWriter` | `from haystack_integrations.components.connectors.neo4j import ...` |
| `from neo4j_haystack.client import Neo4jClient` | `from haystack_integrations.document_stores.neo4j import Neo4jClient` |

Component names, constructor arguments and `run()` inputs are otherwise the same, except for the points below.

Saved pipelines (YAML) contain the old class paths (`neo4j_haystack....`). Re-create and save them again, or
replace the `type:` lines with the new paths.

## 2. Credentials are Secrets

Usernames and passwords are Haystack `Secret`s. The old package wrote passwords in plain text into
`to_dict()` and YAML; now only the env-var names are saved.

```python
# neo4j-haystack
Neo4jDocumentStore(url="bolt://localhost:7687", username="neo4j", password="passw0rd")
Neo4jClientConfig("bolt://localhost:7687", username="neo4j", password="passw0rd", use_env=True)

# haystack-neo4j: by default read from NEO4J_USERNAME / NEO4J_PASSWORD
Neo4jDocumentStore(url="bolt://localhost:7687")
Neo4jClientConfig("bolt://localhost:7687")

# or explicitly
from haystack.utils import Secret
Neo4jClientConfig(
    "bolt://localhost:7687",
    username=Secret.from_env_var("MY_NEO4J_USER"),
    password=Secret.from_env_var("MY_NEO4J_PASSWORD"),
)
```

- Plain strings raise a `TypeError` that says to use a `Secret`.
- `use_env` is removed. It also read `NEO4J_URI` and `NEO4J_DATABASE`; pass `url` / `database` yourself, e.g.
  `os.environ["NEO4J_URI"]`.
- `database` defaults to `None` (the server's default database) instead of `"neo4j"`.
- `auth=` and `driver_config={"auth": ...}` work as before.

## 3. Filters follow Haystack's rules

Same filter syntax, but some filters now return different documents.

| Filter | `neo4j-haystack` | `haystack-neo4j` |
| --- | --- | --- |
| `{"field": "meta.year", ...}` | looked for node property `meta_year`: matched nothing | node property `year` (`"year"` without `meta.` still works) |
| `!=`, `not in` | skipped documents that don't have the field | include them (`None != 2020` is true) |
| `NOT` | a missing field made the whole condition unknown, so the document was dropped | a comparison on a missing field is false, so `NOT` of it is true |
| `== None` / `!= None` | matched nothing | field missing / field present |
| `in` / `not in` with a set or tuple | accepted | `FilterError`: use a list |
| `>`, `>=`, `<`, `<=` with a list, or a string that isn't an ISO date | Neo4j error or no match | `FilterError` |
| invalid filters in general | `Neo4jFilterParserError` (an `Exception`) | `Neo4jFilterParserError`, now a subclass of Haystack's `FilterError` |
| nested meta key `meta.a.b` | property `a_b`: matched nothing | property `a.b` (how nested meta is stored) |

To keep the old `!=` / `not in` behaviour in your own Cypher, build the converter with
`Neo4jQueryConverter("doc", include_null_values_when_not_equal=False)` (from
`haystack_integrations.common.neo4j.filters`).

## 4. Scores

Neo4j's vector search already returns scores between 0 and 1 (for cosine: `(1 + cosine) / 2`). The old store scaled
them a second time, so all results scored between 0.5 and 1.

| `scale_score` | `neo4j-haystack` | `haystack-neo4j` |
| --- | --- | --- |
| `True` (default) | `(neo4j_score + 1) / 2`: range 0.5 to 1 | Neo4j's score: range 0 to 1 |
| `False` | Neo4j's score | cosine: the raw cosine similarity (-1 to 1); l2: Neo4j's score |

If you use a score threshold, adjust it: an old `0.9` corresponds to a new `0.8`.

`Neo4jEmbeddingRetriever.run(scale_score=False)` and `return_embedding=False` are now respected; before, `False`
at run time fell back to the init value.

## 5. Other fixes

| Area | `neo4j-haystack` | `haystack-neo4j` |
| --- | --- | --- |
| Custom `embedding_field` (e.g. `"vector"`) | embeddings were not written; the field leaked into `meta` | works; read back as `Document.embedding` |
| Vector index creation | `db.index.vector.createNodeIndex` (deprecated) | `CREATE VECTOR INDEX ... IF NOT EXISTS` |
| `delete_index()` on a missing index | relied on catching a server error | `DROP INDEX ... IF EXISTS` |
| `Neo4jQueryReader` outputs | declared `records`, `expanded_record`, `error`; returned `first_record` and `error_message` | `records`, `first_record`, `error`, `error_message` |
| `from_dict(data)` | modified `data` | leaves `data` unchanged |
| Haystack 3 `Document.score` warning | score mutated on the returned Document | not mutated |
| `Neo4jEmbeddingRetriever` with filters | filtered only the `top_k` nearest nodes: a selective filter often returned nothing | fetches `max(10 * top_k, 100)` candidates first; `expand_top_k` on the retriever to tune it |
| Embedding or meta list mixing ints and floats (e.g. `[1.0, 0, 0.5]`, numpy floats) | dropped with only a warning: the document lost its embedding | stored as floats |
| `runtime_parameters=["query"]` or `["parameters"]` | Haystack error "cannot override the parameters of the 'run' method" ([#4](https://github.com/prosto/neo4j-haystack/issues/4)) | clear `ValueError` saying what to rename |
| Custom `auth` (e.g. AWS Neptune IAM / SigV4) | `got multiple values for keyword argument 'auth'`, then errors hidden by `AttributeError` / `TypeError` ([#6](https://github.com/prosto/neo4j-haystack/issues/6)) | works via `auth=` or `driver_config["auth"]` |
| `db.index.vector.createNodeIndex` deprecation warning ([#8](https://github.com/prosto/neo4j-haystack/issues/8)) | on Neo4j 5.x / 2025 / Aura | gone; no deprecation notices on Neo4j 5.26 and 2025.12 (Cypher 5 and 25) |

## 6. New: Qdrant

[#7](https://github.com/prosto/neo4j-haystack/issues/7) asked for neo4j-graphrag's `QdrantNeo4jRetriever`. It's
available as `Neo4jQdrantRetriever` (`pip install "haystack-neo4j[qdrant]"`); see the README.

## 7. Not (yet) in `haystack-neo4j`

- Haystack's optional extended store methods (`delete_by_filter`, `update_by_filter`, `count_documents_by_filter`,
  ...) and async methods. Use `delete_all_documents(filters=...)` and `count_documents_with_filter(...)`.
- `filter_policy` on `Neo4jEmbeddingRetriever`: run-time `filters` replace the init filters, as before.
