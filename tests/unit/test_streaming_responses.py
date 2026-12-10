# -*- coding: utf-8 -*-

"""
Tests for Kiro -> OpenAI Responses API streaming conversion.

Tests cover:
- SSE event formatting and ID generation
- Response/usage object construction
- Freeform ("custom") tool input unwrapping
- Streaming event sequence (text, reasoning, tool calls)
- Non-streaming collection into output items
"""

import json

import pytest

from kiro.streaming_responses import (
    build_response_object,
    build_usage,
    collect_responses_response,
    extract_freeform_input,
    format_sse_event,
    generate_custom_tool_call_item_id,
    generate_function_call_item_id,
    generate_message_item_id,
    generate_reasoning_item_id,
    generate_response_id,
    stream_kiro_to_responses,
)


class FakeResponse:
    """Minimal httpx.Response stand-in that streams preset byte chunks."""

    def __init__(self, *chunks: bytes):
        self._chunks = chunks
        self.closed = False

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


class FakeModelCache:
    """
    Minimal ModelInfoCache stand-in.

    Required because token reconciliation calls get_max_input_tokens() whenever
    the stream reports contextUsagePercentage > 0.
    """

    def __init__(self, max_input_tokens: int = 272000):
        self._max_input_tokens = max_input_tokens

    def get_max_input_tokens(self, model_id: str) -> int:
        return self._max_input_tokens


def parse_sse(raw: str):
    """
    Parse an SSE stream into (event_type, data_dict) pairs.

    Args:
        raw: Concatenated SSE text

    Returns:
        List of (event_type, payload) tuples
    """
    events = []
    current_type = None
    for line in raw.split("\n"):
        if line.startswith("event: "):
            current_type = line[len("event: "):]
        elif line.startswith("data: "):
            try:
                events.append((current_type, json.loads(line[len("data: "):])))
            except json.JSONDecodeError:
                pass
    return events


async def collect_stream(**kwargs) -> str:
    """Run stream_kiro_to_responses and concatenate the emitted SSE text."""
    kwargs.setdefault("model", "gpt-5.6-terra")
    kwargs.setdefault("model_cache", FakeModelCache())
    kwargs.setdefault("auth_manager", None)
    chunks = []
    async for chunk in stream_kiro_to_responses(**kwargs):
        chunks.append(chunk)
    return "".join(chunks)


# ==================================================================================================
# Tests for helpers
# ==================================================================================================


class TestResponsesHelpers:
    """Tests for SSE formatting, IDs, and object builders."""

    def test_format_sse_event_injects_type(self):
        """
        What it does: Formats an SSE event with the type injected into the body.
        Goal: Clients read `type` from the JSON payload, not only the event line.
        """
        print("Setup: formatting a delta event...")
        raw = format_sse_event("response.output_text.delta", {"delta": "hi"})
        assert raw.startswith("event: response.output_text.delta\n")
        assert raw.endswith("\n\n")
        payload = json.loads(raw.split("data: ", 1)[1].strip())
        assert payload["type"] == "response.output_text.delta"
        assert payload["delta"] == "hi"

    def test_format_sse_event_preserves_unicode(self):
        """
        What it does: Emits non-ASCII characters literally.
        Goal: ensure_ascii=False keeps multilingual output readable.
        """
        print("Setup: event with non-ASCII text...")
        raw = format_sse_event("x", {"delta": "日本語"})
        assert "日本語" in raw

    def test_id_prefixes_are_distinct(self):
        """
        What it does: Verifies each item type uses its own ID prefix.
        Goal: Distinct prefixes keep item kinds unambiguous in logs and clients.
        """
        print("Setup: generating one ID of each kind...")
        assert generate_response_id().startswith("resp_")
        assert generate_message_item_id().startswith("msg_")
        assert generate_function_call_item_id().startswith("fc_")
        assert generate_custom_tool_call_item_id().startswith("ctc_")
        assert generate_reasoning_item_id().startswith("rs_")

    def test_ids_are_unique(self):
        """
        What it does: Confirms IDs do not repeat.
        Goal: Colliding item IDs would corrupt client-side state.
        """
        print("Setup: generating 50 response IDs...")
        assert len({generate_response_id() for _ in range(50)}) == 50

    def test_build_response_object_shape(self):
        """
        What it does: Builds the response envelope with required fields.
        Goal: Codex reads id/object/status/model/output from this object.
        """
        print("Setup: in_progress response object...")
        obj = build_response_object("resp_1", "m", 123, "in_progress")
        assert obj["id"] == "resp_1"
        assert obj["object"] == "response"
        assert obj["created_at"] == 123
        assert obj["status"] == "in_progress"
        assert obj["output"] == []
        assert "usage" not in obj

    def test_build_response_object_includes_usage_when_given(self):
        """
        What it does: Attaches usage only when provided.
        Goal: Usage is meaningless before completion.
        """
        print("Setup: completed response with usage...")
        obj = build_response_object("r", "m", 1, "completed", output=[], usage=build_usage(5, 7))
        assert obj["usage"]["total_tokens"] == 12

    def test_build_usage_totals_and_details(self):
        """
        What it does: Computes total tokens and nests detail objects.
        Goal: Codex reads reasoning_tokens from output_tokens_details.
        """
        print("Setup: usage with reasoning tokens...")
        usage = build_usage(10, 4, reasoning_tokens=3)
        assert usage["input_tokens"] == 10
        assert usage["output_tokens"] == 4
        assert usage["total_tokens"] == 14
        assert usage["output_tokens_details"]["reasoning_tokens"] == 3
        assert usage["input_tokens_details"]["cached_tokens"] == 0


class TestExtractFreeformInput:
    """
    Tests for unwrapping freeform ("custom") tool input.

    Regression: Codex's `exec` is a custom tool taking raw text. Sending JSON
    arguments made it fail with "invoked with incompatible payload".
    """

    def test_unwraps_wrapper_key(self):
        """
        What it does: Extracts raw text from the wrapper property.
        Goal: The converter wraps freeform input; streaming must unwrap it.
        """
        print("Setup: arguments wrapped under the standard key...")
        tool = {"function": {"arguments": json.dumps({"input": "cat probe.txt"})}}
        assert extract_freeform_input(tool) == "cat probe.txt"

    def test_unwraps_single_key_with_other_name(self):
        """
        What it does: Unwraps a single-property object under any key name.
        Goal: The model may pick a different property name than we suggested.
        """
        print("Setup: single-key object named 'command'...")
        tool = {"function": {"arguments": json.dumps({"command": "ls -la"})}}
        assert extract_freeform_input(tool) == "ls -la"

    def test_passes_through_plain_text(self):
        """
        What it does: Returns non-JSON arguments unchanged.
        Goal: A model emitting raw text directly must still work.
        """
        print("Setup: plain-text arguments...")
        tool = {"function": {"arguments": "echo hello"}}
        assert extract_freeform_input(tool) == "echo hello"

    def test_handles_json_string_scalar(self):
        """
        What it does: Unwraps a bare JSON string.
        Goal: '"text"' should yield text, not the quoted form.
        """
        print("Setup: JSON string scalar...")
        tool = {"function": {"arguments": '"quoted"'}}
        assert extract_freeform_input(tool) == "quoted"

    def test_multi_key_object_returns_raw_json(self):
        """
        What it does: Keeps the full JSON when there are several properties.
        Goal: Guessing which key is "the" input would silently lose data.
        """
        print("Setup: two-property object...")
        raw = json.dumps({"a": "1", "b": "2"})
        tool = {"function": {"arguments": raw}}
        assert extract_freeform_input(tool) == raw

    def test_missing_arguments_defaults_to_empty_object(self):
        """
        What it does: Falls back to "{}" when arguments are absent.
        Goal: Missing arguments must not raise.
        """
        print("Setup: tool with no arguments...")
        assert extract_freeform_input({"function": {}}) == "{}"

    def test_non_string_wrapper_value_returns_raw(self):
        """
        What it does: Keeps raw JSON when the wrapper value is not a string.
        Goal: Only string payloads are valid freeform input.
        """
        print("Setup: wrapper key holding a number...")
        raw = json.dumps({"input": 42})
        assert extract_freeform_input({"function": {"arguments": raw}}) == raw


# ==================================================================================================
# Tests for stream_kiro_to_responses()
# ==================================================================================================


class TestStreamKiroToResponses:
    """Tests for the streaming SSE event sequence."""

    @pytest.mark.asyncio
    async def test_emits_required_event_sequence_for_text(self):
        """
        What it does: Emits the full lifecycle for a text-only answer.
        Goal: This exact sequence was verified against Codex CLI 0.149.1.
        """
        print("Setup: Kiro stream with two content chunks...")
        resp = FakeResponse(b'{"content":"Hello"}{"content":" world"}{"contextUsagePercentage":5.0}')

        events = parse_sse(await collect_stream(response=resp))
        types = [t for t, _ in events]

        assert types[0] == "response.created"
        assert types[1] == "response.in_progress"
        assert "response.output_item.added" in types
        assert "response.content_part.added" in types
        assert types.count("response.output_text.delta") == 2
        assert "response.output_text.done" in types
        assert "response.content_part.done" in types
        assert "response.output_item.done" in types
        assert types[-1] == "response.completed"

    @pytest.mark.asyncio
    async def test_text_deltas_reassemble(self):
        """
        What it does: Streams content as incremental deltas.
        Goal: Concatenated deltas must equal the full answer.
        """
        print("Setup: three content chunks...")
        resp = FakeResponse(b'{"content":"a"}{"content":"b"}{"content":"c"}')
        events = parse_sse(await collect_stream(response=resp))
        deltas = [d["delta"] for t, d in events if t == "response.output_text.delta"]
        assert "".join(deltas) == "abc"

    @pytest.mark.asyncio
    async def test_final_response_contains_output_and_usage(self):
        """
        What it does: Puts completed items and usage in response.completed.
        Goal: Non-streaming-style consumers read the final response object.
        """
        print("Setup: single content chunk...")
        resp = FakeResponse(b'{"content":"done"}{"contextUsagePercentage":1.0}')
        events = parse_sse(await collect_stream(response=resp))
        final = [d for t, d in events if t == "response.completed"][0]["response"]

        assert final["status"] == "completed"
        assert final["output"][0]["type"] == "message"
        assert final["output"][0]["content"][0]["text"] == "done"
        assert final["usage"]["output_tokens"] > 0

    @pytest.mark.asyncio
    async def test_sequence_numbers_are_monotonic(self):
        """
        What it does: Increments sequence_number across all events.
        Goal: Clients use it to detect dropped or reordered events.
        """
        print("Setup: content + reasoning stream...")
        resp = FakeResponse(b'{"text":"think"}{"content":"answer"}')
        events = parse_sse(await collect_stream(response=resp))
        seqs = [d["sequence_number"] for _, d in events if "sequence_number" in d]
        assert seqs == sorted(seqs)
        assert len(seqs) == len(set(seqs))

    @pytest.mark.asyncio
    async def test_native_reasoning_becomes_reasoning_item(self):
        """
        What it does: Maps Kiro native reasoning onto reasoning summary events.
        Goal: Opus/GPT reasoning must surface, not be dropped.
        """
        print("Setup: reasoningContentEvent chunks then content...")
        resp = FakeResponse(b'{"text":"step one"}{"text":" step two"}{"content":"final"}')
        events = parse_sse(await collect_stream(response=resp))
        types = [t for t, _ in events]

        assert "response.reasoning_summary_part.added" in types
        deltas = [d["delta"] for t, d in events if t == "response.reasoning_summary_text.delta"]
        assert "".join(deltas) == "step one step two"

        final = [d for t, d in events if t == "response.completed"][0]["response"]
        kinds = [item["type"] for item in final["output"]]
        assert kinds == ["reasoning", "message"]

    @pytest.mark.asyncio
    async def test_reasoning_tokens_counted_separately(self):
        """
        What it does: Reports reasoning tokens in usage details.
        Goal: Reasoning cost must be visible to the client.
        """
        print("Setup: reasoning + content...")
        resp = FakeResponse(b'{"text":"some reasoning here"}{"content":"ok"}{"contextUsagePercentage":2.0}')
        events = parse_sse(await collect_stream(response=resp))
        final = [d for t, d in events if t == "response.completed"][0]["response"]
        assert final["usage"]["output_tokens_details"]["reasoning_tokens"] > 0

    @pytest.mark.asyncio
    async def test_tool_call_emits_function_call_item(self):
        """
        What it does: Emits function_call events for a regular tool.
        Goal: Standard JSON-argument tools use the function_call wire shape.
        """
        print("Setup: Kiro toolUse stream...")
        resp = FakeResponse(
            b'{"name":"get_weather","toolUseId":"tool_1"}'
            b'{"input":"{\\"city\\":\\"Paris\\"}"}'
            b'{"stop":true}'
        )
        events = parse_sse(await collect_stream(response=resp))
        types = [t for t, _ in events]

        assert "response.function_call_arguments.delta" in types
        assert "response.function_call_arguments.done" in types

        done = [d for t, d in events if t == "response.output_item.done"][0]["item"]
        assert done["type"] == "function_call"
        assert done["name"] == "get_weather"
        assert json.loads(done["arguments"]) == {"city": "Paris"}

    @pytest.mark.asyncio
    async def test_custom_tool_emits_custom_tool_call_item(self):
        """
        What it does: Emits custom_tool_call events for a freeform tool.
        Goal: Regression - function_call for a custom tool makes Codex fail with
              "invoked with incompatible payload".
        """
        print("Setup: toolUse for 'exec' declared as a custom tool...")
        resp = FakeResponse(
            b'{"name":"exec","toolUseId":"tool_1"}'
            b'{"input":"{\\"input\\":\\"cat probe.txt\\"}"}'
            b'{"stop":true}'
        )
        events = parse_sse(await collect_stream(response=resp, custom_tool_names={"exec"}))
        types = [t for t, _ in events]

        assert "response.custom_tool_call_input.delta" in types
        assert "response.custom_tool_call_input.done" in types
        assert "response.function_call_arguments.delta" not in types

        done = [d for t, d in events if t == "response.output_item.done"][0]["item"]
        assert done["type"] == "custom_tool_call"
        assert done["name"] == "exec"
        assert done["input"] == "cat probe.txt"
        assert "arguments" not in done

    @pytest.mark.asyncio
    async def test_same_tool_uses_function_call_when_not_custom(self):
        """
        What it does: Emits function_call when the tool is not declared custom.
        Goal: Isolates custom-tool behavior to the declared set only.
        """
        print("Setup: same 'exec' tool without custom_tool_names...")
        resp = FakeResponse(
            b'{"name":"exec","toolUseId":"t"}{"input":"{\\"input\\":\\"ls\\"}"}{"stop":true}'
        )
        events = parse_sse(await collect_stream(response=resp))
        done = [d for t, d in events if t == "response.output_item.done"][0]["item"]
        assert done["type"] == "function_call"

    @pytest.mark.asyncio
    async def test_text_item_closed_before_tool_call(self):
        """
        What it does: Closes an open text item before emitting a tool call.
        Goal: Overlapping output items would corrupt client state.
        """
        print("Setup: content then tool call...")
        resp = FakeResponse(
            b'{"content":"thinking out loud"}'
            b'{"name":"f","toolUseId":"t"}{"input":"{}"}{"stop":true}'
        )
        events = parse_sse(await collect_stream(response=resp))
        types = [t for t, _ in events]

        first_item_done = types.index("response.output_item.done")
        tool_delta = types.index("response.function_call_arguments.delta")
        assert first_item_done < tool_delta

    @pytest.mark.asyncio
    async def test_output_indexes_increment_per_item(self):
        """
        What it does: Assigns each output item a distinct output_index.
        Goal: Reasoning, text, and tool items must not share an index.
        """
        print("Setup: reasoning + content + tool call...")
        resp = FakeResponse(
            b'{"text":"r"}{"content":"c"}{"name":"f","toolUseId":"t"}{"input":"{}"}{"stop":true}'
        )
        events = parse_sse(await collect_stream(response=resp))
        added = [d["output_index"] for t, d in events if t == "response.output_item.added"]
        assert added == sorted(added)
        assert len(added) == len(set(added))

    @pytest.mark.asyncio
    async def test_empty_stream_still_completes(self):
        """
        What it does: Emits created/in_progress/completed for an empty stream.
        Goal: The client must never hang waiting for a terminal event.
        """
        print("Setup: empty Kiro stream...")
        events = parse_sse(await collect_stream(response=FakeResponse(b"")))
        types = [t for t, _ in events]
        assert types == ["response.created", "response.in_progress", "response.completed"]

    @pytest.mark.asyncio
    async def test_response_is_closed(self):
        """
        What it does: Closes the upstream response when finished.
        Goal: Prevents CLOSE_WAIT connection leaks.
        """
        print("Setup: normal stream...")
        resp = FakeResponse(b'{"content":"x"}')
        await collect_stream(response=resp)
        assert resp.closed is True

    @pytest.mark.asyncio
    async def test_response_id_is_stable_across_events(self):
        """
        What it does: Reuses one response ID for created and completed.
        Goal: Clients correlate events by response ID.
        """
        print("Setup: simple stream...")
        events = parse_sse(await collect_stream(response=FakeResponse(b'{"content":"x"}')))
        created = [d for t, d in events if t == "response.created"][0]["response"]["id"]
        completed = [d for t, d in events if t == "response.completed"][0]["response"]["id"]
        assert created == completed


# ==================================================================================================
# Tests for collect_responses_response()
# ==================================================================================================


class TestCollectResponsesResponse:
    """Tests for non-streaming collection."""

    @pytest.mark.asyncio
    async def test_collects_text_message(self):
        """
        What it does: Builds a completed response with a message item.
        Goal: Non-streaming mode must mirror the streaming result.
        """
        print("Setup: content-only stream...")
        result = await collect_responses_response(
            FakeResponse(b'{"content":"Hello"}{"contextUsagePercentage":1.0}'),
            "gpt-5.6-terra",
            FakeModelCache(),
            None,
        )
        assert result["status"] == "completed"
        assert result["output"][0]["type"] == "message"
        assert result["output"][0]["content"][0]["text"] == "Hello"
        assert result["usage"]["output_tokens"] > 0

    @pytest.mark.asyncio
    async def test_reasoning_precedes_message(self):
        """
        What it does: Orders the reasoning item before the message item.
        Goal: Matches streaming order and the Responses API convention.
        """
        print("Setup: reasoning + content...")
        result = await collect_responses_response(
            FakeResponse(b'{"text":"why"}{"content":"answer"}'), "m", FakeModelCache(), None
        )
        assert [i["type"] for i in result["output"]] == ["reasoning", "message"]

    @pytest.mark.asyncio
    async def test_collects_function_call(self):
        """
        What it does: Emits a function_call item for a regular tool.
        Goal: Tool calls must survive non-streaming collection.
        """
        print("Setup: toolUse stream...")
        result = await collect_responses_response(
            FakeResponse(b'{"name":"f","toolUseId":"t"}{"input":"{\\"a\\":1}"}{"stop":true}'),
            "m",
            FakeModelCache(),
            None,
        )
        calls = [i for i in result["output"] if i["type"] == "function_call"]
        assert calls[0]["name"] == "f"
        assert json.loads(calls[0]["arguments"]) == {"a": 1}

    @pytest.mark.asyncio
    async def test_collects_custom_tool_call(self):
        """
        What it does: Emits a custom_tool_call item for a freeform tool.
        Goal: Consistency with streaming - both modes must agree (repo policy).
        """
        print("Setup: toolUse for a declared custom tool...")
        result = await collect_responses_response(
            FakeResponse(
                b'{"name":"exec","toolUseId":"t"}{"input":"{\\"input\\":\\"ls -la\\"}"}{"stop":true}'
            ),
            "m",
            None,
            None,
            custom_tool_names={"exec"},
        )
        calls = [i for i in result["output"] if i["type"] == "custom_tool_call"]
        assert len(calls) == 1
        assert calls[0]["input"] == "ls -la"
        assert "arguments" not in calls[0]

    @pytest.mark.asyncio
    async def test_empty_stream_yields_no_output_items(self):
        """
        What it does: Returns a completed response with no output items.
        Goal: Boundary case must not raise.
        """
        print("Setup: empty stream...")
        result = await collect_responses_response(FakeResponse(b""), "m", FakeModelCache(), None)
        assert result["status"] == "completed"
        assert result["output"] == []

    @pytest.mark.asyncio
    async def test_echoes_model_name(self):
        """
        What it does: Echoes back the requested model name.
        Goal: Clients verify the model in the response.
        """
        print("Setup: custom model name...")
        result = await collect_responses_response(
            FakeResponse(b'{"content":"x"}'), "gpt-5.6-sol", FakeModelCache(), None
        )
        assert result["model"] == "gpt-5.6-sol"
