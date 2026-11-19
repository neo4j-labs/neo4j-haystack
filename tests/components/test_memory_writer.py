"""
Unit tests for Neo4jMemoryWriter. No network: the MemoryClient is mocked (see tests/memory_stores/memory_fakes.py).

End-to-end tests with a real Neo4j or NAMS are in tests/memory_stores/.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("neo4j_agent_memory")

from haystack.dataclasses import ChatMessage, ToolCall

from haystack_integrations.components.writers.neo4j import Neo4jMemoryWriter
from haystack_integrations.memory_stores.neo4j import ExtractionPolicy
from tests.memory_stores.memory_fakes import attach, fake_client

# ---------------------------------------------------------------- writer


class TestWriter:
    def test_replies_turn_writes_query_and_answer(self, memory_store):
        client = attach(memory_store, fake_client())
        writer = Neo4jMemoryWriter(memory_store, extraction_policy=ExtractionPolicy(user="skip", assistant="skip"))
        out = writer.run(query="q", session_id="s", replies=[ChatMessage.from_assistant("a")], user_id="u")
        calls = [(c.args[1], c.args[2]) for c in client.short_term.add_message.await_args_list]
        assert calls == [("user", "q"), ("assistant", "a")]
        assert all(c.kwargs["user_identifier"] == "u" for c in client.short_term.add_message.await_args_list)
        assert out["messages_written"] == 2
        assert out["trace_id"] is not None

    def test_explicit_preferences_and_facts(self, memory_store):
        client = attach(memory_store, fake_client())
        Neo4jMemoryWriter(memory_store, write_short_term=False, record_reasoning="never").run(
            query="q",
            session_id="s",
            preferences=[{"category": "region", "preference": "Germany", "context": "investing"}],
            facts=[{"subject": "Pravesh", "predicate": "works_at", "object": "Northwind"}],
        )
        client.short_term.add_message.assert_not_awaited()
        assert client.long_term.add_preference.await_args.args == ("region", "Germany")
        assert client.long_term.add_preference.await_args.kwargs["context"] == "investing"
        assert client.long_term.add_fact.await_args.args == ("Pravesh", "works_at", "Northwind")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"preferences": [{"category": "x"}]},
            {"facts": [{"subject": "a", "predicate": "b"}]},
            {"mentions": [{"type": "PERSON"}]},
        ],
    )
    def test_invalid_items_always_raise(self, memory_store, kwargs):
        attach(memory_store, fake_client())
        with pytest.raises(ValueError):
            Neo4jMemoryWriter(memory_store).run(query="q", session_id="s", **kwargs)

    def test_reasoning_steps_and_success_rule(self, memory_store):
        client = attach(memory_store, fake_client())
        ok, bad = ToolCall("search", {"q": 1}, id="c1"), ToolCall("lookup", {}, id="c2")
        transcript = [
            ChatMessage.from_user("q"),
            ChatMessage.from_assistant("thinking", tool_calls=[ok, bad]),
            ChatMessage.from_tool("[]", origin=ok),
            ChatMessage.from_tool("boom", origin=bad, error=True),
            ChatMessage.from_assistant("done"),
        ]
        Neo4jMemoryWriter(memory_store, extraction_policy=ExtractionPolicy(user="skip", assistant="skip")).run(
            query="q", session_id="s", messages=transcript
        )
        rs = client.reasoning
        assert rs.add_step.await_args.kwargs == {"thought": "thinking", "action": "search, lookup"}
        statuses = [
            (c.args[1], c.kwargs["status"].value, c.kwargs["error"]) for c in rs.record_tool_call.await_args_list
        ]
        assert statuses == [("search", "success", None), ("lookup", "error", "boom")]
        outcome = rs.complete_trace.await_args.kwargs["outcome"]
        assert (outcome.success, outcome.summary, outcome.error_kind) == (False, "done", "tool_error")
        assert outcome.metrics == {"tool_calls": 2.0, "tool_errors": 1.0}

    def test_success_input_wins(self, memory_store):
        client = attach(memory_store, fake_client())
        Neo4jMemoryWriter(memory_store).run(
            query="q", session_id="s", replies=[ChatMessage.from_assistant("a")], success=False
        )
        outcome = client.reasoning.complete_trace.await_args.kwargs["outcome"]
        assert (outcome.success, outcome.error_kind) == (False, "marked_failed")

    def test_no_answer_is_recorded_as_failed(self, memory_store):
        client = attach(memory_store, fake_client())
        out = Neo4jMemoryWriter(memory_store).run(query="q", session_id="s", replies=[])
        outcome = client.reasoning.complete_trace.await_args.kwargs["outcome"]
        assert out["trace_id"] is not None
        assert (outcome.success, outcome.summary, outcome.error_kind) == (False, "No answer.", "no_answer")

    def test_tool_call_without_result_is_a_tool_error(self, memory_store):
        client = attach(memory_store, fake_client())
        call = ToolCall("lookup", {}, id="c1")
        transcript = [ChatMessage.from_user("q"), ChatMessage.from_assistant(tool_calls=[call])]
        Neo4jMemoryWriter(memory_store).run(query="q", session_id="s", messages=transcript)
        recorded = client.reasoning.record_tool_call.await_args.kwargs
        assert (recorded["status"].value, recorded["error"]) == ("error", "No result returned.")
        outcome = client.reasoning.complete_trace.await_args.kwargs["outcome"]
        assert (outcome.success, outcome.error_kind) == (False, "tool_error")

    def test_recovered_tool_error_with_success_true_has_no_error_kind(self, memory_store):
        client = attach(memory_store, fake_client())
        call = ToolCall("lookup", {}, id="c1")
        transcript = [
            ChatMessage.from_user("q"),
            ChatMessage.from_assistant(tool_calls=[call]),
            ChatMessage.from_tool("timeout", origin=call, error=True),
            ChatMessage.from_assistant("Answered from cache."),
        ]
        Neo4jMemoryWriter(memory_store).run(query="q", session_id="s", messages=transcript, success=True)
        outcome = client.reasoning.complete_trace.await_args.kwargs["outcome"]
        assert (outcome.success, outcome.error_kind, outcome.metrics["tool_errors"]) == (True, None, 1.0)

    @pytest.mark.parametrize(
        ("mode", "tools", "recorded"),
        [("always", False, True), ("with_tools", False, False), ("with_tools", True, True), ("never", True, False)],
    )
    def test_record_reasoning_modes(self, memory_store, mode, tools, recorded):
        client = attach(memory_store, fake_client())
        call = ToolCall("t", {}, id="c")
        messages = [ChatMessage.from_user("q")]
        if tools:
            messages += [ChatMessage.from_assistant(tool_calls=[call]), ChatMessage.from_tool("{}", origin=call)]
        messages.append(ChatMessage.from_assistant("a"))
        out = Neo4jMemoryWriter(memory_store, record_reasoning=mode).run(query="q", session_id="s", messages=messages)
        assert (out["trace_id"] is not None) is recorded
        assert client.reasoning.start_trace.await_count == int(recorded)

    def test_failure_degrades_with_progress_or_raises(self, memory_store):
        client = attach(memory_store, fake_client())
        client.long_term.add_fact = AsyncMock(side_effect=RuntimeError("write failed"))
        writer = Neo4jMemoryWriter(memory_store, extraction_policy=ExtractionPolicy(user="skip", assistant="skip"))
        out = writer.run(query="q", session_id="s", facts=[{"subject": "a", "predicate": "b", "object": "c"}])
        assert out == {"messages_written": 1, "trace_id": None, "entities": []}
        memory_store.strict = True
        with pytest.raises(RuntimeError):
            writer.run(query="q", session_id="s", facts=[{"subject": "a", "predicate": "b", "object": "c"}])

    def test_run_async(self, memory_store):
        attach(memory_store, fake_client())
        out = asyncio.run(
            Neo4jMemoryWriter(memory_store, record_reasoning="never").run_async(query="q", session_id="s")
        )
        assert out["messages_written"] == 1

    def test_invalid_record_reasoning(self, memory_store):
        with pytest.raises(ValueError):
            Neo4jMemoryWriter(memory_store, record_reasoning="sometimes")
