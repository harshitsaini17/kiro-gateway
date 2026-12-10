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
Streaming logic for converting a Kiro stream to OpenAI Responses API SSE format.

Event sequence emitted (verified against Codex CLI 0.149.1):
    response.created
    response.in_progress
    response.output_item.added          (per output item)
    response.content_part.added         (text items only)
    response.output_text.delta          (repeated)
    response.output_text.done
    response.content_part.done
    response.output_item.done
    response.completed                  (carries final usage)

Tool calls emit function_call items instead of text parts:
    response.output_item.added
    response.function_call_arguments.delta
    response.function_call_arguments.done
    response.output_item.done

Reference: https://platform.openai.com/docs/api-reference/responses-streaming
"""

import json
import time
import uuid
from typing import TYPE_CHECKING, Any, AsyncGenerator, Dict, List, Optional, Set

import httpx
from loguru import logger

from kiro.config import (
    FAKE_REASONING_HANDLING,
    FIRST_TOKEN_MAX_RETRIES,
    FIRST_TOKEN_TIMEOUT,
)
from kiro.converters_responses import FREEFORM_INPUT_KEY
from kiro.parsers import parse_bracket_tool_calls
from kiro.streaming_core import (
    FirstTokenTimeoutError,
    calculate_tokens_from_context_usage,
    collect_stream_to_result,
    parse_kiro_stream,
    stream_with_first_token_retry,
)
from kiro.tokenizer import count_tokens, estimate_request_tokens

if TYPE_CHECKING:
    from kiro.auth import KiroAuthManager
    from kiro.cache import ModelInfoCache

try:
    from kiro.debug_logger import debug_logger
except ImportError:
    debug_logger = None


def generate_response_id() -> str:
    """Generate a unique Responses API response ID."""
    return f"resp_{uuid.uuid4().hex[:24]}"


def generate_message_item_id() -> str:
    """Generate a unique output message item ID."""
    return f"msg_{uuid.uuid4().hex[:24]}"


def generate_function_call_item_id() -> str:
    """Generate a unique function_call item ID."""
    return f"fc_{uuid.uuid4().hex[:24]}"


def generate_reasoning_item_id() -> str:
    """Generate a unique reasoning item ID."""
    return f"rs_{uuid.uuid4().hex[:24]}"


def generate_custom_tool_call_item_id() -> str:
    """Generate a unique custom_tool_call item ID."""
    return f"ctc_{uuid.uuid4().hex[:24]}"


def extract_freeform_input(tool: Dict[str, Any]) -> str:
    """
    Recover the raw text payload for a freeform ("custom") tool call.

    The converter wraps freeform input in a single-property JSON object so that
    Kiro receives a valid schema. Here we unwrap it back to raw text, because
    custom tools expect a plain string - sending JSON instead makes Codex fail
    with "invoked with incompatible payload".

    Falls back to the raw arguments string when it is not the expected wrapper,
    so a model that emits plain text directly still works.

    Args:
        tool: Tool call dict in Kiro/OpenAI shape

    Returns:
        Raw text input for the custom tool
    """
    raw = _normalize_tool_arguments(tool)

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        # Model emitted plain text rather than JSON - use it as-is
        return raw

    if isinstance(parsed, dict):
        value = parsed.get(FREEFORM_INPUT_KEY)
        if isinstance(value, str):
            return value
        # Single-key wrapper under a different name
        if len(parsed) == 1:
            only = next(iter(parsed.values()))
            if isinstance(only, str):
                return only

    if isinstance(parsed, str):
        return parsed

    return raw


def format_sse_event(event_type: str, payload: Dict[str, Any]) -> str:
    """
    Format a payload as a Responses API SSE event.

    Args:
        event_type: Event type (e.g. "response.output_text.delta")
        payload: Event body; the "type" key is injected automatically

    Returns:
        Formatted SSE string
    """
    body = {"type": event_type, **payload}
    return f"event: {event_type}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"


def build_response_object(
    response_id: str,
    model: str,
    created_at: int,
    status: str,
    output: Optional[List[Dict[str, Any]]] = None,
    usage: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a Responses API response object.

    Args:
        response_id: Response ID
        model: Model name echoed back to the client
        created_at: Unix timestamp of creation
        status: "in_progress", "completed", or "failed"
        output: Output items produced so far
        usage: Token usage (only meaningful once completed)

    Returns:
        Response object dictionary
    """
    obj: Dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model,
        "output": output if output is not None else [],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }
    if usage is not None:
        obj["usage"] = usage
    return obj


def build_usage(input_tokens: int, output_tokens: int, reasoning_tokens: int = 0) -> Dict[str, Any]:
    """
    Build a Responses API usage object.

    Args:
        input_tokens: Prompt token count
        output_tokens: Generated token count
        reasoning_tokens: Portion of output tokens spent on reasoning

    Returns:
        Usage dictionary
    """
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }


def _normalize_tool_arguments(tool: Dict[str, Any]) -> str:
    """
    Extract tool call arguments as a JSON string.

    Args:
        tool: Tool call dict in Kiro/OpenAI shape

    Returns:
        JSON-encoded arguments string
    """
    raw = tool.get("function", {}).get("arguments")
    if raw is None:
        raw = tool.get("input")

    if isinstance(raw, str):
        return raw or "{}"
    if isinstance(raw, dict):
        try:
            return json.dumps(raw, ensure_ascii=False)
        except (TypeError, ValueError):
            return "{}"
    return "{}"


def _tool_name(tool: Dict[str, Any]) -> str:
    """Extract a tool call's name from either Kiro or OpenAI shape."""
    return tool.get("function", {}).get("name") or tool.get("name") or ""


async def stream_kiro_to_responses(
    response: httpx.Response,
    model: str,
    model_cache: "ModelInfoCache",
    auth_manager: "KiroAuthManager",
    first_token_timeout: float = FIRST_TOKEN_TIMEOUT,
    request_input: Optional[list] = None,
    request_tools: Optional[list] = None,
    request_instructions: Optional[Any] = None,
    conversation_id: Optional[str] = None,
    custom_tool_names: Optional[Set[str]] = None,
) -> AsyncGenerator[str, None]:
    """
    Convert a Kiro stream to Responses API SSE events.

    Args:
        response: HTTP response carrying the Kiro stream
        model: Model name to echo back
        model_cache: Model cache for token limit lookups
        auth_manager: Authentication manager
        first_token_timeout: First token wait timeout in seconds
        request_input: Original request input items (for token estimation)
        request_tools: Original request tools (for token estimation)
        request_instructions: Original instructions (for token estimation)
        conversation_id: Stable conversation ID for truncation recovery
        custom_tool_names: Names of freeform ("custom") tools, which must be
            emitted as custom_tool_call items rather than function_call items

    Yields:
        SSE-formatted strings

    Raises:
        FirstTokenTimeoutError: If no first token arrives within the timeout
    """
    response_id = generate_response_id()
    created_at = int(time.time())

    input_tokens = 0
    if request_input or request_tools or request_instructions:
        stats = estimate_request_tokens(
            messages=request_input or [],
            tools=request_tools,
            system_prompt=request_instructions,
            apply_claude_correction=False,
        )
        input_tokens = stats["total_tokens"]

    sequence = 0

    def next_seq() -> int:
        nonlocal sequence
        sequence += 1
        return sequence

    # Output item state
    output_index = 0
    completed_items: List[Dict[str, Any]] = []

    text_item_id: Optional[str] = None
    text_item_index: Optional[int] = None
    text_accumulated = ""

    reasoning_item_id: Optional[str] = None
    reasoning_item_index: Optional[int] = None
    reasoning_accumulated = ""

    full_content = ""
    full_thinking = ""
    context_usage_percentage: Optional[float] = None
    emitted_tool_calls = 0

    def close_reasoning_item() -> List[str]:
        """Close an open reasoning item, returning the events to emit."""
        nonlocal reasoning_item_id, reasoning_item_index, output_index, reasoning_accumulated
        if reasoning_item_id is None or reasoning_item_index is None:
            return []

        events = [
            format_sse_event(
                "response.reasoning_summary_text.done",
                {
                    "sequence_number": next_seq(),
                    "item_id": reasoning_item_id,
                    "output_index": reasoning_item_index,
                    "summary_index": 0,
                    "text": reasoning_accumulated,
                },
            ),
            format_sse_event(
                "response.reasoning_summary_part.done",
                {
                    "sequence_number": next_seq(),
                    "item_id": reasoning_item_id,
                    "output_index": reasoning_item_index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": reasoning_accumulated},
                },
            ),
        ]
        item = {
            "id": reasoning_item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning_accumulated}],
        }
        events.append(
            format_sse_event(
                "response.output_item.done",
                {
                    "sequence_number": next_seq(),
                    "output_index": reasoning_item_index,
                    "item": item,
                },
            )
        )
        completed_items.append(item)
        reasoning_item_id = None
        reasoning_item_index = None
        reasoning_accumulated = ""
        output_index += 1
        return events

    def close_text_item() -> List[str]:
        """Close an open text message item, returning the events to emit."""
        nonlocal text_item_id, text_item_index, output_index, text_accumulated
        if text_item_id is None or text_item_index is None:
            return []

        part = {"type": "output_text", "text": text_accumulated, "annotations": []}
        events = [
            format_sse_event(
                "response.output_text.done",
                {
                    "sequence_number": next_seq(),
                    "item_id": text_item_id,
                    "output_index": text_item_index,
                    "content_index": 0,
                    "text": text_accumulated,
                },
            ),
            format_sse_event(
                "response.content_part.done",
                {
                    "sequence_number": next_seq(),
                    "item_id": text_item_id,
                    "output_index": text_item_index,
                    "content_index": 0,
                    "part": part,
                },
            ),
        ]
        item = {
            "id": text_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part],
        }
        events.append(
            format_sse_event(
                "response.output_item.done",
                {
                    "sequence_number": next_seq(),
                    "output_index": text_item_index,
                    "item": item,
                },
            )
        )
        completed_items.append(item)
        text_item_id = None
        text_item_index = None
        text_accumulated = ""
        output_index += 1
        return events

    def emit_custom_tool_call(tool: Dict[str, Any], name: str) -> List[str]:
        """
        Emit a complete custom_tool_call output item (freeform tool).

        Custom tools take raw text, not JSON arguments. Emitting a function_call
        for them makes Codex fail with "invoked with incompatible payload".
        """
        nonlocal output_index, emitted_tool_calls

        raw_input = extract_freeform_input(tool)
        item_id = generate_custom_tool_call_item_id()
        call_id = tool.get("id") or f"call_{uuid.uuid4().hex[:24]}"
        idx = output_index

        events = [
            format_sse_event(
                "response.output_item.added",
                {
                    "sequence_number": next_seq(),
                    "output_index": idx,
                    "item": {
                        "id": item_id,
                        "type": "custom_tool_call",
                        "status": "in_progress",
                        "name": name,
                        "input": "",
                        "call_id": call_id,
                    },
                },
            ),
            format_sse_event(
                "response.custom_tool_call_input.delta",
                {
                    "sequence_number": next_seq(),
                    "item_id": item_id,
                    "output_index": idx,
                    "delta": raw_input,
                },
            ),
            format_sse_event(
                "response.custom_tool_call_input.done",
                {
                    "sequence_number": next_seq(),
                    "item_id": item_id,
                    "output_index": idx,
                    "input": raw_input,
                },
            ),
        ]
        done_item = {
            "id": item_id,
            "type": "custom_tool_call",
            "status": "completed",
            "name": name,
            "input": raw_input,
            "call_id": call_id,
        }
        events.append(
            format_sse_event(
                "response.output_item.done",
                {"sequence_number": next_seq(), "output_index": idx, "item": done_item},
            )
        )
        completed_items.append(done_item)
        output_index += 1
        emitted_tool_calls += 1
        return events

    def emit_function_call(tool: Dict[str, Any]) -> List[str]:
        """Emit a complete tool call output item (function_call or custom_tool_call)."""
        nonlocal output_index, emitted_tool_calls

        name = _tool_name(tool)
        if not name:
            return []

        # Freeform tools use a different wire shape
        if name in (custom_tool_names or frozenset()):
            return emit_custom_tool_call(tool, name)

        arguments = _normalize_tool_arguments(tool)
        item_id = generate_function_call_item_id()
        call_id = tool.get("id") or f"call_{uuid.uuid4().hex[:24]}"
        idx = output_index

        pending = {
            "id": item_id,
            "type": "function_call",
            "status": "in_progress",
            "name": name,
            "arguments": "",
            "call_id": call_id,
        }
        events = [
            format_sse_event(
                "response.output_item.added",
                {"sequence_number": next_seq(), "output_index": idx, "item": pending},
            ),
            format_sse_event(
                "response.function_call_arguments.delta",
                {
                    "sequence_number": next_seq(),
                    "item_id": item_id,
                    "output_index": idx,
                    "delta": arguments,
                },
            ),
            format_sse_event(
                "response.function_call_arguments.done",
                {
                    "sequence_number": next_seq(),
                    "item_id": item_id,
                    "output_index": idx,
                    "arguments": arguments,
                },
            ),
        ]
        done_item = {
            "id": item_id,
            "type": "function_call",
            "status": "completed",
            "name": name,
            "arguments": arguments,
            "call_id": call_id,
        }
        events.append(
            format_sse_event(
                "response.output_item.done",
                {"sequence_number": next_seq(), "output_index": idx, "item": done_item},
            )
        )
        completed_items.append(done_item)
        output_index += 1
        emitted_tool_calls += 1
        return events

    try:
        in_progress = build_response_object(
            response_id, model, created_at, "in_progress"
        )
        yield format_sse_event(
            "response.created",
            {"sequence_number": next_seq(), "response": in_progress},
        )
        yield format_sse_event(
            "response.in_progress",
            {"sequence_number": next_seq(), "response": in_progress},
        )

        async for event in parse_kiro_stream(response, first_token_timeout):
            if event.type == "thinking" and event.thinking_content:
                chunk = event.thinking_content
                full_thinking += chunk

                # Reasoning must not interleave with an open text item
                for ev in close_text_item():
                    yield ev

                if reasoning_item_id is None:
                    reasoning_item_id = generate_reasoning_item_id()
                    reasoning_item_index = output_index
                    yield format_sse_event(
                        "response.output_item.added",
                        {
                            "sequence_number": next_seq(),
                            "output_index": reasoning_item_index,
                            "item": {
                                "id": reasoning_item_id,
                                "type": "reasoning",
                                "status": "in_progress",
                                "summary": [],
                            },
                        },
                    )
                    yield format_sse_event(
                        "response.reasoning_summary_part.added",
                        {
                            "sequence_number": next_seq(),
                            "item_id": reasoning_item_id,
                            "output_index": reasoning_item_index,
                            "summary_index": 0,
                            "part": {"type": "summary_text", "text": ""},
                        },
                    )

                reasoning_accumulated += chunk
                yield format_sse_event(
                    "response.reasoning_summary_text.delta",
                    {
                        "sequence_number": next_seq(),
                        "item_id": reasoning_item_id,
                        "output_index": reasoning_item_index,
                        "summary_index": 0,
                        "delta": chunk,
                    },
                )

            elif event.type == "content" and event.content:
                content = event.content
                full_content += content

                for ev in close_reasoning_item():
                    yield ev

                if text_item_id is None:
                    text_item_id = generate_message_item_id()
                    text_item_index = output_index
                    yield format_sse_event(
                        "response.output_item.added",
                        {
                            "sequence_number": next_seq(),
                            "output_index": text_item_index,
                            "item": {
                                "id": text_item_id,
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            },
                        },
                    )
                    yield format_sse_event(
                        "response.content_part.added",
                        {
                            "sequence_number": next_seq(),
                            "item_id": text_item_id,
                            "output_index": text_item_index,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        },
                    )

                text_accumulated += content
                yield format_sse_event(
                    "response.output_text.delta",
                    {
                        "sequence_number": next_seq(),
                        "item_id": text_item_id,
                        "output_index": text_item_index,
                        "content_index": 0,
                        "delta": content,
                    },
                )

            elif event.type == "tool_use" and event.tool_use:
                for ev in close_reasoning_item():
                    yield ev
                for ev in close_text_item():
                    yield ev
                for ev in emit_function_call(event.tool_use):
                    yield ev

            elif event.type == "context_usage" and event.context_usage_percentage is not None:
                context_usage_percentage = event.context_usage_percentage

        # Bracket-style tool calls embedded in text content
        bracket_tools = parse_bracket_tool_calls(full_content)
        if bracket_tools:
            for ev in close_reasoning_item():
                yield ev
            for ev in close_text_item():
                yield ev
            for tool in bracket_tools:
                for ev in emit_function_call(tool):
                    yield ev

        # Close anything still open
        for ev in close_reasoning_item():
            yield ev
        for ev in close_text_item():
            yield ev

        # Token accounting
        output_tokens = count_tokens(full_content + full_thinking)
        reasoning_tokens = count_tokens(full_thinking) if full_thinking else 0

        if context_usage_percentage is not None:
            prompt_tokens, _, prompt_source, _ = calculate_tokens_from_context_usage(
                context_usage_percentage, output_tokens, model_cache, model
            )
            if prompt_source != "unknown":
                input_tokens = prompt_tokens

        stream_completed_normally = context_usage_percentage is not None
        content_truncated = (
            not stream_completed_normally
            and len(full_content) > 0
            and emitted_tool_calls == 0
        )
        if content_truncated:
            logger.error(
                f"Content truncated by Kiro API (Responses): stream ended without "
                f"completion signals, length={len(full_content)} chars."
            )

        completed = build_response_object(
            response_id,
            model,
            created_at,
            "completed",
            output=completed_items,
            usage=build_usage(input_tokens, output_tokens, reasoning_tokens),
        )
        yield format_sse_event(
            "response.completed",
            {"sequence_number": next_seq(), "response": completed},
        )

        logger.debug(
            f"[Responses Streaming] Completed: input_tokens={input_tokens}, "
            f"output_tokens={output_tokens}, items={len(completed_items)}, "
            f"tool_calls={emitted_tool_calls}"
        )

    except FirstTokenTimeoutError:
        raise
    except GeneratorExit:
        logger.debug("Client disconnected (GeneratorExit)")
        raise
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e) if str(e) else "(empty message)"
        logger.error(
            f"Error during Responses streaming: [{error_type}] {error_msg}", exc_info=True
        )
        failed = build_response_object(
            response_id, model, created_at, "failed", output=completed_items
        )
        failed["error"] = {"code": "server_error", "message": error_msg}
        yield format_sse_event(
            "response.failed", {"sequence_number": next_seq(), "response": failed}
        )
        raise
    finally:
        try:
            await response.aclose()
        except Exception as close_error:
            logger.debug(f"Error closing response: {close_error}")


async def collect_responses_response(
    response: httpx.Response,
    model: str,
    model_cache: "ModelInfoCache",
    auth_manager: "KiroAuthManager",
    request_input: Optional[list] = None,
    request_tools: Optional[list] = None,
    request_instructions: Optional[Any] = None,
    custom_tool_names: Optional[Set[str]] = None,
) -> dict:
    """
    Collect a full Kiro stream into a non-streaming Responses API result.

    Args:
        response: HTTP response carrying the Kiro stream
        model: Model name to echo back
        model_cache: Model cache for token limit lookups
        auth_manager: Authentication manager
        request_input: Original request input items (for token estimation)
        request_tools: Original request tools (for token estimation)
        request_instructions: Original instructions (for token estimation)
        custom_tool_names: Names of freeform ("custom") tools, which must be
            emitted as custom_tool_call items rather than function_call items

    Returns:
        Complete Responses API response object
    """
    response_id = generate_response_id()
    created_at = int(time.time())

    input_tokens = 0
    if request_input or request_tools or request_instructions:
        stats = estimate_request_tokens(
            messages=request_input or [],
            tools=request_tools,
            system_prompt=request_instructions,
            apply_claude_correction=False,
        )
        input_tokens = stats["total_tokens"]

    result = await collect_stream_to_result(response)

    output_items: List[Dict[str, Any]] = []

    if result.thinking_content:
        output_items.append(
            {
                "id": generate_reasoning_item_id(),
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": result.thinking_content}],
            }
        )

    if result.content:
        output_items.append(
            {
                "id": generate_message_item_id(),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": result.content, "annotations": []}
                ],
            }
        )

    tool_calls = list(result.tool_calls)
    tool_calls.extend(parse_bracket_tool_calls(result.content))

    custom_names = custom_tool_names or frozenset()
    for tool in tool_calls:
        name = _tool_name(tool)
        if not name:
            continue

        call_id = tool.get("id") or f"call_{uuid.uuid4().hex[:24]}"

        if name in custom_names:
            # Freeform tool - raw text input, not JSON arguments
            output_items.append(
                {
                    "id": generate_custom_tool_call_item_id(),
                    "type": "custom_tool_call",
                    "status": "completed",
                    "name": name,
                    "input": extract_freeform_input(tool),
                    "call_id": call_id,
                }
            )
            continue

        output_items.append(
            {
                "id": generate_function_call_item_id(),
                "type": "function_call",
                "status": "completed",
                "name": name,
                "arguments": _normalize_tool_arguments(tool),
                "call_id": call_id,
            }
        )

    output_tokens = count_tokens(result.content + result.thinking_content)
    reasoning_tokens = count_tokens(result.thinking_content) if result.thinking_content else 0

    if result.context_usage_percentage is not None:
        prompt_tokens, _, prompt_source, _ = calculate_tokens_from_context_usage(
            result.context_usage_percentage, output_tokens, model_cache, model
        )
        if prompt_source != "unknown":
            input_tokens = prompt_tokens

    logger.debug(
        f"[Responses Non-Streaming] Completed: input_tokens={input_tokens}, "
        f"output_tokens={output_tokens}, items={len(output_items)}"
    )

    return build_response_object(
        response_id,
        model,
        created_at,
        "completed",
        output=output_items,
        usage=build_usage(input_tokens, output_tokens, reasoning_tokens),
    )


async def stream_with_first_token_retry_responses(
    make_request,
    model: str,
    model_cache: "ModelInfoCache",
    auth_manager: "KiroAuthManager",
    initial_response: Optional[httpx.Response] = None,
    max_retries: int = FIRST_TOKEN_MAX_RETRIES,
    first_token_timeout: float = FIRST_TOKEN_TIMEOUT,
    request_input: Optional[list] = None,
    request_tools: Optional[list] = None,
    request_instructions: Optional[Any] = None,
    custom_tool_names: Optional[Set[str]] = None,
) -> AsyncGenerator[str, None]:
    """
    Stream Responses API SSE with automatic retry on first token timeout.

    Args:
        make_request: Coroutine factory creating a fresh upstream request
        model: Model name
        model_cache: Model cache
        auth_manager: Authentication manager
        initial_response: Pre-validated response to use on the first attempt
        max_retries: Maximum attempts
        first_token_timeout: First token wait timeout in seconds
        request_input: Original request input items (for token estimation)
        request_tools: Original request tools (for token estimation)
        request_instructions: Original instructions (for token estimation)
        custom_tool_names: Names of freeform ("custom") tools, which must be
            emitted as custom_tool_call items rather than function_call items

    Yields:
        SSE-formatted strings
    """

    def create_http_error(status_code: int, error_text: str) -> Exception:
        return Exception(
            json.dumps(
                {
                    "error": {
                        "type": "api_error",
                        "message": f"Upstream API error: {error_text}",
                    }
                }
            )
        )

    def create_timeout_error(retries: int, timeout: float) -> Exception:
        return Exception(
            json.dumps(
                {
                    "error": {
                        "type": "timeout_error",
                        "message": (
                            f"Model did not respond within {timeout}s after "
                            f"{retries} attempts. Please try again."
                        ),
                    }
                }
            )
        )

    async def stream_processor(resp: httpx.Response) -> AsyncGenerator[str, None]:
        async for chunk in stream_kiro_to_responses(
            resp,
            model,
            model_cache,
            auth_manager,
            first_token_timeout=first_token_timeout,
            request_input=request_input,
            request_tools=request_tools,
            request_instructions=request_instructions,
            custom_tool_names=custom_tool_names,
        ):
            yield chunk

    async for chunk in stream_with_first_token_retry(
        make_request=make_request,
        stream_processor=stream_processor,
        initial_response=initial_response,
        max_retries=max_retries,
        first_token_timeout=first_token_timeout,
        on_http_error=create_http_error,
        on_all_retries_failed=create_timeout_error,
    ):
        yield chunk
