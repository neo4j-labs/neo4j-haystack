# Third-party notices

`haystack-neo4j` is licensed under the MIT License in [LICENSE](LICENSE). The files listed below are derived from
other projects and are also covered by the notices that follow.

## neo4j-haystack

Source: https://github.com/prosto/neo4j-haystack (v2.2.1). Ported to Haystack 3 and modified; the changes are
described in [MIGRATION.md](MIGRATION.md).

Files derived from it (each starts with a short notice pointing here):

| File in this repository | Derived from |
| --- | --- |
| `src/haystack_integrations/common/neo4j/client.py` | `neo4j_haystack/client/neo4j_client.py` |
| `src/haystack_integrations/common/neo4j/filters.py` | `neo4j_haystack/metadata_filter/parser.py`, `neo4j_query_converter.py` |
| `src/haystack_integrations/common/neo4j/serialization.py` | `neo4j_haystack/serialization/` |
| `src/haystack_integrations/common/neo4j/errors.py` | `neo4j_haystack/errors.py` |
| `src/haystack_integrations/document_stores/neo4j/document_store.py` | `neo4j_haystack/document_stores/neo4j_store.py`, `utils.py` |
| `src/haystack_integrations/components/retrievers/neo4j/embedding_retriever.py` | `neo4j_haystack/components/neo4j_retriever.py` |
| `src/haystack_integrations/components/retrievers/neo4j/dynamic_retriever.py` | `neo4j_haystack/components/neo4j_retriever.py` |
| `src/haystack_integrations/components/connectors/neo4j/query_reader.py` | `neo4j_haystack/components/neo4j_query_reader.py` |
| `src/haystack_integrations/components/connectors/neo4j/query_writer.py` | `neo4j_haystack/components/neo4j_query_writer.py` |
| `tests/common/test_client_config.py`, `tests/common/test_filters.py` | `tests/neo4j_haystack/client/`, `metadata_filter/` |
| `tests/document_stores/test_document_store.py` | `tests/neo4j_haystack/document_stores/` |
| `tests/components/test_embedding_retriever.py`, `test_dynamic_retriever.py`, `test_query_reader.py`, `test_query_writer.py` | `tests/neo4j_haystack/components/` |

```
MIT License

Copyright (c) 2023-present Sergey Bondarenco <sergey.bondarenco@outlook.com>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
