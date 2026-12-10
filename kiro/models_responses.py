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
Pydantic models for the OpenAI Responses API (/v1/responses).

The Responses API is the successor to Chat Completions and is the ONLY wire
protocol accepted by Codex CLI >= 0.149.1 (which rejects wire_api = "chat").

Key structural differences from Chat Completions:
- Messages live in `input` (not `messages`) as a list of typed items
- Text lives in content parts of type "input_text" (not plain strings)
- The "developer" role replaces "system"
- Tools may arrive inside an `additional_tools` input item, grouped into
  namespaces, instead of the top-level `tools` field

Models are intentionally permissive (extra="allow") because Codex sends many
client-specific fields (client_metadata, prompt_cache_key, verbosity, ...) that
we must accept without rejecting the request.

Reference: https://platform.openai.com/docs/api-reference/responses
"""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class ResponsesContentPart(BaseModel):
    """
    A single content part inside an input item.

    Attributes:
        type: Part type ("input_text", "output_text", "input_image", ...)
        text: Text payload for textual parts
    """

    type: Optional[str] = None
    text: Optional[str] = None

    model_config = {"extra": "allow"}


class ResponsesInputItem(BaseModel):
    """
    A single item in the `input` array.

    Codex emits several item shapes:
    - {"type": "message", "role": "developer"|"user", "content": [parts]}
    - {"type": "additional_tools", "role": "developer", "tools": [namespaces]}
    - {"type": "function_call", "name": ..., "arguments": ..., "call_id": ...}
    - {"type": "function_call_output", "call_id": ..., "output": ...}

    Attributes:
        type: Item type
        role: Message role, when the item is a message
        content: String or list of content parts
        tools: Tool/namespace definitions (for "additional_tools" items)
        name: Tool name (for function_call items)
        arguments: JSON-encoded tool arguments (for function_call items)
        call_id: Tool call correlation id
        output: Tool result payload (for function_call_output items)
        id: Item id assigned by the client
    """

    type: Optional[str] = None
    role: Optional[str] = None
    content: Optional[Union[str, List[ResponsesContentPart]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    name: Optional[str] = None
    arguments: Optional[Union[str, Dict[str, Any]]] = None
    call_id: Optional[str] = None
    output: Optional[Any] = None
    id: Optional[str] = None

    model_config = {"extra": "allow"}


class ResponsesRequest(BaseModel):
    """
    Request body for POST /v1/responses.

    Attributes:
        model: Model ID
        input: Conversation items (string shorthand also accepted)
        instructions: Top-level system instructions
        stream: Whether to stream the response as SSE
        tools: Top-level tool definitions (Codex uses additional_tools instead)
        tool_choice: Tool selection strategy
        parallel_tool_calls: Whether parallel tool calls are permitted
        reasoning: Reasoning options, e.g. {"effort": "medium"}
        max_output_tokens: Upper bound on generated tokens
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        store: Whether the provider should persist the response
        include: Extra fields to include in the response
        metadata: Arbitrary client metadata
    """

    model: str
    input: Optional[Union[str, List[ResponsesInputItem]]] = None
    instructions: Optional[str] = None
    stream: bool = False

    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None

    reasoning: Optional[Dict[str, Any]] = None
    max_output_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None

    store: Optional[bool] = None
    include: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None

    model_config = {"extra": "allow"}


class ResponsesUsage(BaseModel):
    """
    Token usage for a Responses API result.

    Attributes:
        input_tokens: Prompt token count
        output_tokens: Generated token count
        total_tokens: Sum of input and output tokens
        input_tokens_details: Breakdown of input tokens (e.g. cached_tokens)
        output_tokens_details: Breakdown of output tokens (e.g. reasoning_tokens)
    """

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_tokens_details: Dict[str, Any] = Field(default_factory=lambda: {"cached_tokens": 0})
    output_tokens_details: Dict[str, Any] = Field(
        default_factory=lambda: {"reasoning_tokens": 0}
    )

    model_config = {"extra": "allow"}
