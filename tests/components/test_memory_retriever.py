"""
Unit tests for Neo4jMemoryRetriever. No network: the MemoryClient is mocked (see tests/memory_stores/memory_fakes.py).

End-to-end tests with a real Neo4j or NAMS are in tests/memory_stores/.
"""

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("neo4j_agent_memory")


from haystack_integrations.components.retrievers.neo4j import Neo4jMemoryRetriever
from haystack_integrations.memory_stores.neo4j import RecallConfig
from tests.memory_stores.memory_fakes import attach, fake_client

# ---------------------------------------------------------------- retriever


def pref(text, sim=0.8):
    return SimpleNamespace(
        id=uuid.uuid4(), category="region", preference=text, context=None, confidence=1.0, metadata={"similarity": sim}
    )


class TestRetriever:
    def test_messages_order_and_outputs(self, memory_store):
        client = attach(memory_store, fake_client())
        client.query.cypher.return_value = [
            {"id": "1", "role": "user", "content": "earlier"},
            {"id": "2", "role": "assistant", "content": "reply"},
        ]
        client.long_term.search_preferences.return_value = [pref("Focus on Germany")]
        trace = SimpleNamespace(
            id=uuid.uuid4(), task="find companies", outcome="Acme", success=True, metadata={"similarity": 0.9}
        )
        client.reasoning.get_similar_traces.return_value = [trace]
        step = SimpleNamespace(tool_calls=[SimpleNamespace(tool_name="search"), SimpleNamespace(tool_name="search")])
        client.reasoning.get_trace_with_steps.return_value = SimpleNamespace(steps=[step])

        out = Neo4jMemoryRetriever(memory_store, system_prompt="sys").run(query="now", session_id="s")
        assert out["messages"][0].text == "sys"
        assert out["messages"][1].meta == {"neo4j_memory": "recall"}
        assert [m.text for m in out["messages"]][2:] == ["earlier", "reply", "now"]
        assert "- [region] Focus on Germany" in out["context"]
        assert "- find companies -> Acme (tools: search)" in out["context"]
        assert out["memories"]["traces"][0]["tools"] == ["search"]
        assert set(out["memories"]) == {"preferences", "entities", "facts", "traces"}
        json.dumps(out["memories"])

    def test_no_memory_message_when_nothing_recalled(self, memory_store):
        attach(memory_store, fake_client())
        out = Neo4jMemoryRetriever(memory_store).run(query="q", session_id="s")
        assert out["context"] == ""
        assert [m.text for m in out["messages"]] == ["q"]

    def test_read_switches(self, memory_store):
        client = attach(memory_store, fake_client())
        recall = RecallConfig(read_short_term=False, read_long_term=False, read_reasoning=False)
        Neo4jMemoryRetriever(memory_store, recall=recall).run(query="q", session_id="s")
        client.query.cypher.assert_not_awaited()
        client.long_term.search_preferences.assert_not_awaited()
        client.reasoning.get_similar_traces.assert_not_awaited()

    def test_failed_traces_are_recalled_with_reasons(self, memory_store):
        client = attach(memory_store, fake_client())
        ok = SimpleNamespace(
            id="t1", task="German AI", outcome="Aleph Alpha", success=True, metadata={"similarity": 0.9}
        )
        bad = SimpleNamespace(
            id="t2", task="French AI", outcome="No answer.", success=False, metadata={"similarity": 0.8}
        )
        client.reasoning.get_similar_traces.return_value = [ok, bad]
        steps = {
            "t1": [
                SimpleNamespace(
                    tool_calls=[SimpleNamespace(tool_name="search", status="success", error=None, result="[]")]
                )
            ],
            "t2": [
                SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            tool_name="search", status=SimpleNamespace(value="error"), error="HTTP 503", result=None
                        )
                    ]
                )
            ],
        }
        client.reasoning.get_trace_with_steps.side_effect = lambda trace_id: SimpleNamespace(steps=steps[trace_id])

        async def cypher(query, params):
            if "error_kind" in query:
                return [{"id": "t2", "error_kind": "tool_error"}]
            return []  # history

        client.query.cypher = AsyncMock(side_effect=cypher)
        out = Neo4jMemoryRetriever(memory_store).run(query="AI companies", session_id="s")

        assert client.reasoning.get_similar_traces.await_args.kwargs["success_only"] is False
        failed = out["memories"]["traces"][1]
        assert (failed["success"], failed["error_kind"], failed["errors"]) == (
            False,
            "tool_error",
            [{"tool": "search", "error": "HTTP 503"}],
        )
        assert out["memories"]["traces"][0]["error_kind"] is None
        assert "Similar past tasks that succeeded:\n- German AI -> Aleph Alpha (tools: search)" in out["context"]
        assert "- French AI -> No answer. [tool_error] search: HTTP 503" in out["context"]

    def test_successful_traces_only(self, memory_store):
        client = attach(memory_store, fake_client())
        Neo4jMemoryRetriever(memory_store, recall=RecallConfig(include_failed_traces=False)).run(
            query="q", session_id="s"
        )
        assert client.reasoning.get_similar_traces.await_args.kwargs["success_only"] is True

    def test_thresholds_and_trace_tools_switch(self, memory_store):
        client = attach(memory_store, fake_client())
        client.reasoning.get_similar_traces.return_value = [
            SimpleNamespace(id=1, task="t", outcome="o", success=True, metadata={})
        ]
        recall = RecallConfig(preference_threshold=0.11, include_facts=False, include_trace_tools=False)
        Neo4jMemoryRetriever(memory_store, recall=recall).run(query="q", session_id="s")
        assert client.long_term.search_preferences.await_args.kwargs["threshold"] == 0.11
        client.long_term.search_facts.assert_not_awaited()
        client.reasoning.get_trace_with_steps.assert_not_awaited()

    def test_template_override(self, memory_store):
        client = attach(memory_store, fake_client())
        client.long_term.search_preferences.return_value = [pref("A"), pref("B")]
        recall = RecallConfig(template="Prefs: {{ preferences | map(attribute='preference') | join('; ') }}")
        assert (
            Neo4jMemoryRetriever(memory_store, recall=recall).run(query="q", session_id="s")["context"] == "Prefs: A; B"
        )

    def test_run_async(self, memory_store):
        attach(memory_store, fake_client())
        out = asyncio.run(Neo4jMemoryRetriever(memory_store).run_async(query="q", session_id="s"))
        assert [m.text for m in out["messages"]] == ["q"]

    def test_failure_degrades_or_raises(self, memory_store):
        memory_store._connected = AsyncMock(side_effect=ConnectionError("down"))
        out = Neo4jMemoryRetriever(memory_store, system_prompt="sys").run(query="q", session_id="s")
        assert [m.text for m in out["messages"]] == ["sys", "q"]
        memory_store.strict = True
        with pytest.raises(ConnectionError):
            Neo4jMemoryRetriever(memory_store).run(query="q", session_id="s")

    def test_rejects_non_store(self):
        with pytest.raises(ValueError, match="Neo4jMemoryStore"):
            Neo4jMemoryRetriever(object())
