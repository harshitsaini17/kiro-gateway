# -*- coding: utf-8 -*-

"""
Tests for the OpenAI Responses API -> Kiro converters.

Tests cover:
- Text extraction from content parts
- Tool definition flattening (namespaces)
- Tool conversion (function + custom/freeform)
- Custom tool name detection
- Input item conversion (messages, tool calls, tool results)
- Thinking config extraction from reasoning.effort
- Full request -> Kiro payload conversion
"""

import json

import pytest

from kiro.converters_responses import (
    FREEFORM_INPUT_KEY,
    collect_request_tool_definitions,
    convert_responses_input,
    convert_responses_tools,
    extract_custom_tool_names,
    extract_text_from_parts,
    extract_thinking_config_from_responses,
    flatten_tool_definitions,
    responses_to_kiro,
)
from kiro.models_responses import ResponsesRequest


def make_request(**kwargs) -> ResponsesRequest:
    """Build a ResponsesRequest with sensible defaults for tests."""
    payload = {"model": "gpt-5.6-terra"}
    payload.update(kwargs)
    return ResponsesRequest(**payload)


# ==================================================================================================
# Tests for extract_text_from_parts()
# ==================================================================================================


class TestExtractTextFromParts:
    """Tests for text extraction from Responses API content."""

    def test_extracts_plain_string(self):
        """
        What it does: Passes a bare string through.
        Goal: The Responses API allows string shorthand for content.
        """
        print("Setup: bare string content...")
        assert extract_text_from_parts("hello") == "hello"

    def test_extracts_input_text_parts(self):
        """
        What it does: Concatenates input_text parts.
        Goal: This is the shape Codex actually sends.
        """
        print("Setup: two input_text parts...")
        content = [
            {"type": "input_text", "text": "Hello "},
            {"type": "input_text", "text": "world"},
        ]
        assert extract_text_from_parts(content) == "Hello world"

    def test_extracts_output_text_parts(self):
        """
        What it does: Handles output_text parts (assistant turns).
        Goal: Prior assistant messages replayed in history must survive.
        """
        print("Setup: output_text part...")
        assert extract_text_from_parts([{"type": "output_text", "text": "answer"}]) == "answer"

    def test_ignores_non_text_parts(self):
        """
        What it does: Skips image/file parts.
        Goal: Non-text parts must not inject placeholder junk into the prompt.
        """
        print("Setup: mixed text and image parts...")
        content = [
            {"type": "input_text", "text": "look:"},
            {"type": "input_image", "image_url": "https://example.com/x.png"},
        ]
        assert extract_text_from_parts(content) == "look:"

    def test_accepts_typeless_part_with_text(self):
        """
        What it does: Accepts a part with text but no explicit type.
        Goal: Be lenient with clients that omit the type field.
        """
        print("Setup: part with text but no type...")
        assert extract_text_from_parts([{"text": "bare"}]) == "bare"

    def test_returns_empty_for_none(self):
        """
        What it does: Returns empty string for None.
        Goal: Items with no content must not crash conversion.
        """
        print("Setup: None content...")
        assert extract_text_from_parts(None) == ""

    def test_returns_empty_for_empty_list(self):
        """
        What it does: Returns empty string for an empty parts list.
        Goal: Boundary case.
        """
        print("Setup: empty list...")
        assert extract_text_from_parts([]) == ""

    def test_handles_pydantic_parts(self):
        """
        What it does: Extracts text from Pydantic content part objects.
        Goal: FastAPI hands us parsed models, not raw dicts.
        """
        print("Setup: parsed ResponsesRequest with Pydantic parts...")
        req = make_request(
            input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "pyd"}]}]
        )
        assert extract_text_from_parts(req.input[0].content) == "pyd"

    def test_ignores_part_with_empty_text(self):
        """
        What it does: Skips parts whose text is empty.
        Goal: Empty strings must not affect the result.
        """
        print("Setup: empty-text part...")
        assert extract_text_from_parts([{"type": "input_text", "text": ""}]) == ""


# ==================================================================================================
# Tests for flatten_tool_definitions()
# ==================================================================================================


class TestFlattenToolDefinitions:
    """Tests for namespace flattening of tool definitions."""

    def test_flattens_namespace(self):
        """
        What it does: Pulls tools out of a namespace container.
        Goal: Codex nests every tool inside namespaces ("functions", "collaboration").
        """
        print("Setup: one namespace with two tools...")
        raw = [
            {
                "type": "namespace",
                "name": "functions",
                "tools": [{"name": "a", "type": "function"}, {"name": "b", "type": "function"}],
            }
        ]
        flat = flatten_tool_definitions(raw)
        assert [t["name"] for t in flat] == ["a", "b"]

    def test_flattens_nested_namespaces(self):
        """
        What it does: Recurses through nested namespaces.
        Goal: Guard against a single-level-only implementation.
        """
        print("Setup: namespace inside namespace...")
        raw = [
            {
                "type": "namespace",
                "name": "outer",
                "tools": [
                    {"type": "namespace", "name": "inner", "tools": [{"name": "deep"}]},
                ],
            }
        ]
        assert [t["name"] for t in flatten_tool_definitions(raw)] == ["deep"]

    def test_passes_through_flat_tools(self):
        """
        What it does: Leaves already-flat tools untouched.
        Goal: Standard OpenAI clients send a flat tools list.
        """
        print("Setup: flat tool list...")
        raw = [{"name": "solo", "type": "function"}]
        assert flatten_tool_definitions(raw) == raw

    def test_handles_none_and_empty(self):
        """
        What it does: Returns an empty list for None/empty input.
        Goal: Requests without tools must not crash.
        """
        print("Setup: None and empty list...")
        assert flatten_tool_definitions(None) == []
        assert flatten_tool_definitions([]) == []

    def test_skips_non_dict_entries(self):
        """
        What it does: Ignores malformed non-dict entries.
        Goal: A hostile/buggy client must not crash the gateway.
        """
        print("Setup: list containing a string and None...")
        raw = ["bogus", None, {"name": "ok"}]
        assert [t["name"] for t in flatten_tool_definitions(raw)] == ["ok"]

    def test_skips_empty_namespace(self):
        """
        What it does: Drops a namespace with no tools.
        Goal: Empty namespaces must contribute nothing.
        """
        print("Setup: empty namespace...")
        assert flatten_tool_definitions([{"type": "namespace", "name": "x", "tools": []}]) == []


# ==================================================================================================
# Tests for convert_responses_tools() and custom tool detection
# ==================================================================================================


class TestConvertResponsesTools:
    """Tests for tool conversion to unified format."""

    def test_converts_function_tool_with_schema(self):
        """
        What it does: Preserves the JSON Schema of a function tool.
        Goal: Real parameters must reach Kiro unchanged.
        """
        print("Setup: function tool with parameters...")
        schema = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
        tools = convert_responses_tools([{"type": "function", "name": "search", "description": "d", "parameters": schema}])
        assert len(tools) == 1
        assert tools[0].name == "search"
        assert tools[0].description == "d"
        assert tools[0].input_schema == schema

    def test_custom_tool_gets_freeform_fallback_schema(self):
        """
        What it does: Substitutes a wrapper schema for custom (freeform) tools.
        Goal: Kiro requires an object schema, but custom tools declare only a grammar.
        """
        print("Setup: custom tool with lark grammar format...")
        tools = convert_responses_tools(
            [{"type": "custom", "name": "exec", "format": {"type": "grammar", "syntax": "lark"}}]
        )
        assert len(tools) == 1
        assert tools[0].input_schema["type"] == "object"
        assert FREEFORM_INPUT_KEY in tools[0].input_schema["properties"]

    def test_unwraps_nested_function_key(self):
        """
        What it does: Reads the spec from a nested "function" object.
        Goal: Chat-Completions-style tool definitions must still work.
        """
        print("Setup: OpenAI-style nested function definition...")
        raw = [{"type": "function", "function": {"name": "n", "description": "dd", "parameters": {"type": "object"}}}]
        tools = convert_responses_tools(raw)
        assert tools[0].name == "n"
        assert tools[0].description == "dd"

    def test_deduplicates_by_name(self):
        """
        What it does: Keeps only the first tool for a repeated name.
        Goal: Duplicate names would be rejected or behave unpredictably upstream.
        """
        print("Setup: same tool name twice...")
        raw = [
            {"name": "dup", "type": "function", "parameters": {"type": "object"}},
            {"name": "dup", "type": "function", "parameters": {"type": "object"}},
        ]
        assert len(convert_responses_tools(raw)) == 1

    def test_skips_tools_without_name(self):
        """
        What it does: Drops tools that have no name.
        Goal: A nameless tool is unusable and would break the Kiro payload.
        """
        print("Setup: tool without a name...")
        assert convert_responses_tools([{"type": "function", "parameters": {}}]) is None

    def test_returns_none_when_no_tools(self):
        """
        What it does: Returns None rather than an empty list.
        Goal: build_kiro_payload expects None when there are no tools.
        """
        print("Setup: None input...")
        assert convert_responses_tools(None) is None

    def test_empty_parameters_falls_back(self):
        """
        What it does: Replaces an empty parameters dict with the wrapper schema.
        Goal: An empty schema is not valid for Kiro.
        """
        print("Setup: tool with parameters={}...")
        tools = convert_responses_tools([{"name": "e", "type": "function", "parameters": {}}])
        assert FREEFORM_INPUT_KEY in tools[0].input_schema["properties"]


class TestCustomToolDetection:
    """
    Tests for identifying freeform ("custom") tools.

    Regression: emitting function_call for a custom tool makes Codex fail with
    "Fatal error: tool exec invoked with incompatible payload".
    """

    def test_detects_custom_tool(self):
        """
        What it does: Returns names of type="custom" tools.
        Goal: The streaming layer needs these to pick the right wire shape.
        """
        print("Setup: mixed custom and function tools...")
        raw = [{"type": "custom", "name": "exec"}, {"type": "function", "name": "wait"}]
        assert extract_custom_tool_names(raw) == {"exec"}

    def test_detects_custom_tool_inside_namespace(self):
        """
        What it does: Finds custom tools nested in namespaces.
        Goal: This is exactly how Codex ships `exec`.
        """
        print("Setup: custom tool inside a namespace...")
        raw = [{"type": "namespace", "name": "functions", "tools": [{"type": "custom", "name": "exec"}]}]
        assert extract_custom_tool_names(raw) == {"exec"}

    def test_returns_empty_set_without_custom_tools(self):
        """
        What it does: Returns an empty set when all tools are functions.
        Goal: Normal clients must not trigger custom_tool_call emission.
        """
        print("Setup: only function tools...")
        assert extract_custom_tool_names([{"type": "function", "name": "f"}]) == set()

    def test_collects_from_top_level_and_additional_tools(self):
        """
        What it does: Gathers tools from both `tools` and `additional_tools`.
        Goal: Codex sends tools as an input item, not the top-level field.
        """
        print("Setup: request with both tool sources...")
        req = make_request(
            tools=[{"type": "function", "name": "top"}],
            input=[
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [{"type": "namespace", "name": "ns", "tools": [{"type": "custom", "name": "exec"}]}],
                }
            ],
        )
        names = {t["name"] for t in collect_request_tool_definitions(req)}
        assert names == {"top", "exec"}
        assert extract_custom_tool_names(collect_request_tool_definitions(req)) == {"exec"}


# ==================================================================================================
# Tests for convert_responses_input()
# ==================================================================================================


class TestConvertResponsesInput:
    """Tests for input item -> unified message conversion."""

    def test_developer_role_becomes_system_prompt(self):
        """
        What it does: Routes developer-role text into the system prompt.
        Goal: "developer" is the Responses API replacement for "system".
        """
        print("Setup: developer + user messages...")
        req = make_request(
            input=[
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "SYS"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            ]
        )
        messages, system, _ = convert_responses_input(req)
        assert system == "SYS"
        assert [m.role for m in messages] == ["user"]
        assert messages[0].content == "hi"

    def test_instructions_merged_into_system_prompt(self):
        """
        What it does: Prepends top-level instructions to the system prompt.
        Goal: Both instruction channels must be honored.
        """
        print("Setup: instructions + developer message...")
        req = make_request(
            instructions="FIRST",
            input=[{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "SECOND"}]}],
        )
        _, system, _ = convert_responses_input(req)
        assert system == "FIRST\n\nSECOND"

    def test_string_input_shorthand(self):
        """
        What it does: Treats a bare string input as a single user message.
        Goal: The API permits this shorthand.
        """
        print("Setup: input as plain string...")
        messages, system, tools = convert_responses_input(make_request(input="just this"))
        assert len(messages) == 1
        assert messages[0].role == "user"
        assert messages[0].content == "just this"
        assert tools is None

    def test_function_call_becomes_assistant_tool_call(self):
        """
        What it does: Converts a function_call item to an assistant tool call.
        Goal: Multi-turn tool conversations must round-trip.
        """
        print("Setup: function_call item...")
        req = make_request(
            input=[{"type": "function_call", "name": "get_x", "arguments": '{"a":1}', "call_id": "call_1"}]
        )
        messages, _, _ = convert_responses_input(req)
        assert messages[0].role == "assistant"
        assert messages[0].tool_calls[0]["function"]["name"] == "get_x"
        assert messages[0].tool_calls[0]["id"] == "call_1"

    def test_function_call_with_dict_arguments(self):
        """
        What it does: JSON-encodes dict arguments.
        Goal: Kiro expects arguments as a JSON string.
        """
        print("Setup: function_call with dict arguments...")
        req = make_request(input=[{"type": "function_call", "name": "f", "arguments": {"k": "v"}, "call_id": "c"}])
        messages, _, _ = convert_responses_input(req)
        assert json.loads(messages[0].tool_calls[0]["function"]["arguments"]) == {"k": "v"}

    def test_function_call_output_becomes_tool_result(self):
        """
        What it does: Converts function_call_output to a user tool result.
        Goal: Tool results must be correlated by call_id.
        """
        print("Setup: function_call_output item...")
        req = make_request(input=[{"type": "function_call_output", "call_id": "call_1", "output": "RESULT"}])
        messages, _, _ = convert_responses_input(req)
        assert messages[0].role == "user"
        assert messages[0].tool_results[0]["tool_use_id"] == "call_1"
        assert messages[0].tool_results[0]["content"] == "RESULT"

    def test_empty_tool_output_gets_placeholder(self):
        """
        What it does: Substitutes a placeholder for empty tool output.
        Goal: Kiro rejects empty tool result content.
        """
        print("Setup: function_call_output with empty output...")
        req = make_request(input=[{"type": "function_call_output", "call_id": "c", "output": ""}])
        messages, _, _ = convert_responses_input(req)
        assert messages[0].tool_results[0]["content"] == "(empty result)"

    def test_dict_tool_output_is_serialized(self):
        """
        What it does: Serializes structured tool output to text.
        Goal: Non-string output must not be dropped.
        """
        print("Setup: function_call_output with dict output...")
        req = make_request(input=[{"type": "function_call_output", "call_id": "c", "output": {"z": 9}}])
        messages, _, _ = convert_responses_input(req)
        assert "9" in messages[0].tool_results[0]["content"]

    def test_reasoning_items_are_skipped(self):
        """
        What it does: Drops reasoning items from the input.
        Goal: Reasoning is model-internal and carries no user intent.
        """
        print("Setup: reasoning item between user messages...")
        req = make_request(
            input=[
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "internal"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "visible"}]},
            ]
        )
        messages, _, _ = convert_responses_input(req)
        assert len(messages) == 1
        assert messages[0].content == "visible"

    def test_additional_tools_item_is_not_a_message(self):
        """
        What it does: Consumes additional_tools as tools, not as a message.
        Goal: Tool definitions must never leak into the conversation text.
        """
        print("Setup: additional_tools item + user message...")
        req = make_request(
            input=[
                {"type": "additional_tools", "role": "developer", "tools": [{"name": "t", "type": "function", "parameters": {"type": "object"}}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            ]
        )
        messages, system, tools = convert_responses_input(req)
        assert len(messages) == 1
        assert system == ""
        assert tools is not None and tools[0].name == "t"

    def test_assistant_message_preserved(self):
        """
        What it does: Keeps assistant-role messages as assistant.
        Goal: Conversation history roles must be preserved.
        """
        print("Setup: assistant message...")
        req = make_request(
            input=[{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "prior"}]}]
        )
        messages, _, _ = convert_responses_input(req)
        assert messages[0].role == "assistant"

    def test_empty_text_messages_are_dropped(self):
        """
        What it does: Skips messages with no extractable text.
        Goal: Empty messages would produce invalid Kiro history entries.
        """
        print("Setup: message with only an image part...")
        req = make_request(
            input=[{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "x"}]}]
        )
        messages, _, _ = convert_responses_input(req)
        assert messages == []


# ==================================================================================================
# Tests for extract_thinking_config_from_responses()
# ==================================================================================================


class TestThinkingConfigFromResponses:
    """Tests for reasoning.effort -> ThinkingConfig mapping."""

    def test_absent_reasoning_enables_default(self):
        """
        What it does: Enables thinking with the default budget when reasoning is absent.
        Goal: Match the OpenAI/Anthropic adapters' default-on behavior.
        """
        print("Setup: no reasoning field...")
        cfg = extract_thinking_config_from_responses(make_request())
        assert cfg.enabled is True
        assert cfg.budget_tokens is None

    def test_effort_none_disables_thinking(self):
        """
        What it does: Disables thinking for effort="none".
        Goal: Codex sends effort="none" and must not get injected tags.
        """
        print("Setup: reasoning.effort='none'...")
        cfg = extract_thinking_config_from_responses(make_request(reasoning={"effort": "none"}))
        assert cfg.enabled is False

    def test_effort_high_scales_budget(self):
        """
        What it does: Derives a budget from effort and max_output_tokens.
        Goal: Budget must scale with the output limit.
        """
        print("Setup: effort='high', max_output_tokens=10000...")
        cfg = extract_thinking_config_from_responses(
            make_request(reasoning={"effort": "high"}, max_output_tokens=10000)
        )
        assert cfg.enabled is True
        assert cfg.budget_tokens == 8000

    def test_unknown_effort_falls_back_to_default(self):
        """
        What it does: Falls back to the default budget for an unrecognized effort.
        Goal: A new upstream effort level must not crash the request.
        """
        print("Setup: effort='ludicrous'...")
        cfg = extract_thinking_config_from_responses(make_request(reasoning={"effort": "ludicrous"}))
        assert cfg.enabled is True
        assert cfg.budget_tokens is None

    def test_non_dict_reasoning_ignored(self):
        """
        What it does: Ignores a non-dict reasoning value.
        Goal: Malformed input must not raise.
        """
        print("Setup: reasoning as a string...")
        req = make_request()
        req.reasoning = "high"  # bypass validation deliberately
        cfg = extract_thinking_config_from_responses(req)
        assert cfg.enabled is True

    def test_reasoning_without_effort_key(self):
        """
        What it does: Treats reasoning without an effort key as default-on.
        Goal: Codex sends {"effort":..., "context":...}; other keys may appear alone.
        """
        print("Setup: reasoning={'context': 'all_turns'}...")
        cfg = extract_thinking_config_from_responses(make_request(reasoning={"context": "all_turns"}))
        assert cfg.enabled is True
        assert cfg.budget_tokens is None


# ==================================================================================================
# Tests for responses_to_kiro()
# ==================================================================================================


class TestResponsesToKiro:
    """Tests for full request -> Kiro payload conversion."""

    def test_builds_valid_kiro_payload(self):
        """
        What it does: Produces a well-formed Kiro conversationState payload.
        Goal: End-to-end structural contract with the Kiro API.
        """
        print("Setup: simple user request...")
        req = make_request(
            input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}]
        )
        payload = responses_to_kiro(req, "conv-1", "arn:test")

        state = payload["conversationState"]
        assert state["conversationId"] == "conv-1"
        assert payload["profileArn"] == "arn:test"
        msg = state["currentMessage"]["userInputMessage"]
        assert "hello" in msg["content"]
        assert msg["modelId"] == "gpt-5.6-terra"

    def test_tools_reach_payload(self):
        """
        What it does: Places converted tools into userInputMessageContext.
        Goal: Tool definitions must survive the whole conversion chain.
        """
        print("Setup: request with a function tool...")
        req = make_request(
            input=[
                {"type": "additional_tools", "role": "developer", "tools": [
                    {"type": "function", "name": "mytool", "description": "d",
                     "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}
                ]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
            ]
        )
        payload = responses_to_kiro(req, "c", "arn")
        tools = payload["conversationState"]["currentMessage"]["userInputMessage"]["userInputMessageContext"]["tools"]
        assert any(t["toolSpecification"]["name"] == "mytool" for t in tools)

    def test_raises_without_messages(self):
        """
        What it does: Raises ValueError when there is nothing to send.
        Goal: The route layer converts this into a 400, not a 500.
        """
        print("Setup: request with only a developer message...")
        req = make_request(
            input=[{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "sys only"}]}]
        )
        with pytest.raises(ValueError):
            responses_to_kiro(req, "c", "arn")

    def test_model_name_is_normalized(self):
        """
        What it does: Normalizes the model name for Kiro.
        Goal: Dated/dashed client names must map to Kiro IDs.
        """
        print("Setup: model='claude-haiku-4-5-20251001'...")
        req = make_request(
            model="claude-haiku-4-5-20251001",
            input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}]}],
        )
        payload = responses_to_kiro(req, "c", "arn")
        assert payload["conversationState"]["currentMessage"]["userInputMessage"]["modelId"] == "claude-haiku-4.5"
