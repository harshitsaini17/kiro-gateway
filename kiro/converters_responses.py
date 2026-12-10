# -*- coding: utf-8 -*-

# Kiro Gateway
# https://github.com/jwadow/kiro-gateway
# Copyright (C) 2025 Jwadow
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""
Converters for the OpenAI Responses API (/v1/responses) -> Kiro API.

This is a thin adapter on top of converters_core: it normalizes the Responses
API request shape into UnifiedMessage/UnifiedTool and then delegates payload
assembly to build_kiro_payload(), exactly like the OpenAI and Anthropic adapters.

Responses-specific handling:
- `instructions` and "developer" role items both become the system prompt
- Text lives in content parts of type "input_text"/"output_text"
- Tools may arrive nested inside an `additional_tools` item, grouped into
  namespaces, which we flatten into a single tool list
- `reasoning.effort` maps onto the shared ThinkingConfig
"""

import json
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from kiro.config import HIDDEN_MODELS
from kiro.converters_core import (
    ThinkingConfig,
    UnifiedMessage,
    UnifiedTool,
    build_kiro_payload,
)
from kiro.model_resolver import get_model_id_for_kiro
from kiro.models_responses import ResponsesRequest

# Roles that carry system-level instructions in the Responses API.
# "developer" is the Responses API replacement for "system".
_SYSTEM_ROLES = frozenset({"system", "developer"})

# Content part types that carry plain text.
_TEXT_PART_TYPES = frozenset({"input_text", "output_text", "text", "summary_text"})

# Property name used to wrap freeform ("custom") tool input in a JSON Schema.
#
# Responses API "custom" tools (e.g. Codex's `exec`) take raw text governed by a
# grammar, not JSON arguments. Kiro requires an object schema for every tool, so
# we wrap the freeform payload in a single string property. The streaming layer
# unwraps it again when emitting custom_tool_call items, so the client sees the
# raw text it expects. Both sides must agree on this key.
FREEFORM_INPUT_KEY = "input"

# Fallback JSON Schema for tools that declare no `parameters`.
_FREEFORM_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        FREEFORM_INPUT_KEY: {
            "type": "string",
            "description": "Raw freeform input for this tool.",
        }
    },
    "required": [FREEFORM_INPUT_KEY],
}


def extract_text_from_parts(content: Any) -> str:
    """
    Extract plain text from a Responses API content field.

    Content may be a bare string or a list of content parts. Only textual part
    types contribute; non-text parts (images, files) are ignored here.

    Args:
        content: String, list of parts (dicts or Pydantic models), or None

    Returns:
        Concatenated text, or an empty string when there is none

    Examples:
        >>> extract_text_from_parts("hello")
        'hello'
        >>> extract_text_from_parts([{"type": "input_text", "text": "a"}])
        'a'
    """
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return str(content)

    parts: List[str] = []
    for part in content:
        if isinstance(part, dict):
            part_type = part.get("type")
            text = part.get("text")
        else:
            part_type = getattr(part, "type", None)
            text = getattr(part, "text", None)

        # Accept parts with no explicit type but with text (lenient clients)
        if text and (part_type in _TEXT_PART_TYPES or part_type is None):
            parts.append(text)

    return "".join(parts)


def flatten_tool_definitions(raw_tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Flatten Responses API tool definitions into a flat list.

    Codex groups tools into namespace containers:
        [{"type": "namespace", "name": "functions", "tools": [ ...actual... ]}]

    Namespaces may nest, so this recurses. Non-namespace entries pass through.

    Args:
        raw_tools: Tool definitions, possibly containing namespace containers

    Returns:
        Flat list of concrete tool definition dicts
    """
    if not raw_tools:
        return []

    flat: List[Dict[str, Any]] = []
    for tool in raw_tools:
        if not isinstance(tool, dict):
            continue

        nested = tool.get("tools")
        if tool.get("type") == "namespace" or isinstance(nested, list):
            if isinstance(nested, list):
                flat.extend(flatten_tool_definitions(nested))
            continue

        flat.append(tool)

    return flat


def extract_custom_tool_names(raw_tools: Optional[List[Dict[str, Any]]]) -> set:
    """
    Collect the names of freeform ("custom") tools.

    Custom tools accept raw text governed by a grammar rather than JSON
    arguments. The streaming layer needs these names so it can emit
    `custom_tool_call` items instead of `function_call` items - sending the
    wrong shape makes Codex fail with
    "Fatal error: tool <name> invoked with incompatible payload".

    Args:
        raw_tools: Tool definitions, possibly namespaced

    Returns:
        Set of tool names whose type is "custom"

    Examples:
        >>> extract_custom_tool_names([{"type": "custom", "name": "exec"}])
        {'exec'}
    """
    custom: set = set()
    for tool in flatten_tool_definitions(raw_tools):
        if tool.get("type") == "custom":
            name = tool.get("name")
            if name:
                custom.add(name)
    return custom


def collect_request_tool_definitions(
    request: ResponsesRequest,
) -> List[Dict[str, Any]]:
    """
    Gather every raw tool definition from a Responses API request.

    Tools may arrive either in the top-level `tools` field or nested inside an
    `additional_tools` input item (which is what Codex sends).

    Args:
        request: Parsed Responses API request

    Returns:
        Flat list of raw tool definition dicts (namespaces resolved)
    """
    collected: List[Dict[str, Any]] = list(request.tools or [])

    raw_input = request.input
    if isinstance(raw_input, list):
        for item in raw_input:
            item_tools = getattr(item, "tools", None)
            if item_tools:
                collected.extend(item_tools)

    return flatten_tool_definitions(collected)


def convert_responses_tools(
    raw_tools: Optional[List[Dict[str, Any]]],
) -> Optional[List[UnifiedTool]]:
    """
    Convert Responses API tool definitions to unified format.

    Handles both "function" tools (which carry a JSON Schema in `parameters`)
    and "custom" tools (freeform, no schema) by substituting a permissive
    object schema for the latter.

    Args:
        raw_tools: Tool definitions, possibly namespaced

    Returns:
        List of UnifiedTool, or None when there are no usable tools
    """
    flat = flatten_tool_definitions(raw_tools)
    if not flat:
        return None

    unified: List[UnifiedTool] = []
    seen: set = set()

    for tool in flat:
        # Function tools may nest their definition under "function"
        spec = tool.get("function") if isinstance(tool.get("function"), dict) else tool

        name = spec.get("name") or tool.get("name")
        if not name or name in seen:
            continue
        seen.add(name)

        schema = spec.get("parameters") or spec.get("input_schema")
        if not isinstance(schema, dict) or not schema:
            # "custom"/freeform tool - Kiro still requires an object schema
            schema = dict(_FREEFORM_TOOL_SCHEMA)
            logger.debug(
                f"Responses tool '{name}' has no JSON Schema "
                f"(type={tool.get('type')!r}); using freeform fallback schema"
            )

        unified.append(
            UnifiedTool(
                name=name,
                description=spec.get("description") or tool.get("description"),
                input_schema=schema,
            )
        )

    return unified or None


def _stringify_tool_output(output: Any) -> str:
    """
    Normalize a function_call_output payload to text.

    Args:
        output: Raw output (string, list of parts, or arbitrary JSON)

    Returns:
        Text representation, never empty
    """
    if isinstance(output, str):
        return output or "(empty result)"

    if isinstance(output, list):
        text = extract_text_from_parts(output)
        if text:
            return text

    if isinstance(output, dict):
        for key in ("output", "content", "text"):
            value = output.get(key)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, list):
                text = extract_text_from_parts(value)
                if text:
                    return text

    if output is None:
        return "(empty result)"

    try:
        return json.dumps(output, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(output)


def _normalize_arguments(arguments: Any) -> str:
    """
    Normalize tool call arguments to a JSON string.

    Args:
        arguments: JSON string or dict

    Returns:
        JSON-encoded arguments string
    """
    if isinstance(arguments, str):
        return arguments or "{}"
    if isinstance(arguments, dict):
        try:
            return json.dumps(arguments, ensure_ascii=False)
        except (TypeError, ValueError):
            return "{}"
    return "{}"


def convert_responses_input(
    request: ResponsesRequest,
) -> Tuple[List[UnifiedMessage], str, Optional[List[UnifiedTool]]]:
    """
    Convert a Responses API request into unified messages, system prompt and tools.

    System-level text (from `instructions` and any developer/system items) is
    collected separately, because build_kiro_payload() expects the system prompt
    apart from the conversation.

    Args:
        request: Parsed Responses API request

    Returns:
        Tuple of (unified_messages, system_prompt, unified_tools)
    """
    system_parts: List[str] = []
    if request.instructions:
        system_parts.append(request.instructions)

    messages: List[UnifiedMessage] = []
    # Tools can come from the top-level field or from additional_tools items
    collected_tools: List[Dict[str, Any]] = list(request.tools or [])

    raw_input = request.input

    # Shorthand: input may be a bare string prompt
    if isinstance(raw_input, str):
        if raw_input:
            messages.append(UnifiedMessage(role="user", content=raw_input))
        system_prompt = "\n\n".join(p for p in system_parts if p)
        return messages, system_prompt, convert_responses_tools(collected_tools)

    for item in raw_input or []:
        item_type = getattr(item, "type", None)
        role = getattr(item, "role", None)

        # Tool definitions delivered as a conversation item
        if item_type == "additional_tools" or (
            getattr(item, "tools", None) and item_type != "message"
        ):
            item_tools = getattr(item, "tools", None)
            if item_tools:
                collected_tools.extend(item_tools)
            continue

        # Assistant tool call
        if item_type in ("function_call", "custom_tool_call"):
            name = getattr(item, "name", None)
            if not name:
                continue
            call_id = getattr(item, "call_id", None) or getattr(item, "id", None) or ""
            messages.append(
                UnifiedMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": _normalize_arguments(
                                    getattr(item, "arguments", None)
                                ),
                            },
                        }
                    ],
                )
            )
            continue

        # Tool result
        if item_type in ("function_call_output", "custom_tool_call_output"):
            call_id = getattr(item, "call_id", None) or getattr(item, "id", None) or ""
            messages.append(
                UnifiedMessage(
                    role="user",
                    content="",
                    tool_results=[
                        {
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": _stringify_tool_output(
                                getattr(item, "output", None)
                            ),
                        }
                    ],
                )
            )
            continue

        # Reasoning items are model-internal; they carry no user intent
        if item_type == "reasoning":
            continue

        text = extract_text_from_parts(getattr(item, "content", None))

        if role in _SYSTEM_ROLES:
            if text:
                system_parts.append(text)
            continue

        if not text:
            continue

        messages.append(
            UnifiedMessage(role="assistant" if role == "assistant" else "user", content=text)
        )

    system_prompt = "\n\n".join(p for p in system_parts if p)
    return messages, system_prompt, convert_responses_tools(collected_tools)


def extract_thinking_config_from_responses(request: ResponsesRequest) -> ThinkingConfig:
    """
    Extract thinking configuration from a Responses API request.

    Maps `reasoning.effort` onto the shared ThinkingConfig:
    - "none" -> disabled
    - other levels -> enabled, budget scaled from max_output_tokens
    - absent -> enabled with default budget

    Args:
        request: Parsed Responses API request

    Returns:
        ThinkingConfig for the core layer
    """
    reasoning = request.reasoning if isinstance(request.reasoning, dict) else None
    if not reasoning:
        return ThinkingConfig(enabled=True, budget_tokens=None)

    effort = reasoning.get("effort")
    if effort == "none":
        logger.debug("Responses reasoning effort='none' -> thinking disabled")
        return ThinkingConfig(enabled=False, budget_tokens=None)

    if not effort:
        return ThinkingConfig(enabled=True, budget_tokens=None)

    # Reuse the OpenAI effort -> budget mapping for consistency
    from kiro.converters_openai import reasoning_effort_to_budget

    max_tokens = request.max_output_tokens or 4096
    try:
        budget = reasoning_effort_to_budget(max_tokens, effort)
    except (KeyError, TypeError):
        logger.warning(f"Unknown reasoning effort {effort!r}; using default budget")
        return ThinkingConfig(enabled=True, budget_tokens=None)

    logger.debug(
        f"Extracted thinking config from Responses: effort={effort!r}, budget={budget}"
    )
    return ThinkingConfig(enabled=True, budget_tokens=budget)


def responses_to_kiro(
    request: ResponsesRequest, conversation_id: str, profile_arn: str
) -> dict:
    """
    Convert a Responses API request to a Kiro API payload.

    Main entry point for Responses -> Kiro conversion.

    Args:
        request: Parsed Responses API request
        conversation_id: Unique conversation ID
        profile_arn: AWS CodeWhisperer profile ARN

    Returns:
        Payload dictionary for POST /generateAssistantResponse

    Raises:
        ValueError: If there are no messages to send
    """
    unified_messages, system_prompt, unified_tools = convert_responses_input(request)
    model_id = get_model_id_for_kiro(request.model, HIDDEN_MODELS)
    thinking_config = extract_thinking_config_from_responses(request)

    logger.debug(
        f"Converting Responses request: model={request.model} -> {model_id}, "
        f"messages={len(unified_messages)}, "
        f"tools={len(unified_tools) if unified_tools else 0}, "
        f"system_prompt_length={len(system_prompt)}, "
        f"thinking_enabled={thinking_config.enabled}"
    )

    result = build_kiro_payload(
        messages=unified_messages,
        system_prompt=system_prompt,
        model_id=model_id,
        tools=unified_tools,
        conversation_id=conversation_id,
        profile_arn=profile_arn,
        thinking_config=thinking_config,
    )

    return result.payload
