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
Utility functions for Kiro Gateway.

Contains functions for fingerprint generation, header formatting,
and other common utilities.
"""

import hashlib
import uuid
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from kiro.auth import KiroAuthManager


def get_machine_fingerprint() -> str:
    """
    Generates a unique machine fingerprint based on hostname and username.
    
    Used for User-Agent formation to identify a specific gateway installation.
    
    Returns:
        SHA256 hash of the string "{hostname}-{username}-kiro-gateway"
    """
    try:
        import socket
        import getpass
        
        hostname = socket.gethostname()
        username = getpass.getuser()
        unique_string = f"{hostname}-{username}-kiro-gateway"
        
        return hashlib.sha256(unique_string.encode()).hexdigest()
    except Exception as e:
        logger.warning(f"Failed to get machine fingerprint: {e}")
        return hashlib.sha256(b"default-kiro-gateway").hexdigest()


def get_kiro_headers(auth_manager: "KiroAuthManager", token: str) -> dict:
    """
    Builds headers for Kiro API requests.
    
    Includes all necessary headers for authentication and identification:
    - Authorization with Bearer token
    - User-Agent with fingerprint
    - AWS CodeWhisperer specific headers
    
    Args:
        auth_manager: Authentication manager for obtaining fingerprint
        token: Access token for authorization
    
    Returns:
        Dictionary with headers for HTTP request
    """
    fingerprint = auth_manager.fingerprint
    
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/x-amz-json-1.0",
        "x-amz-target": "AmazonCodeWhispererStreamingService.GenerateAssistantResponse",
        "User-Agent": _build_user_agent(fingerprint),
        "x-amz-user-agent": _build_amz_user_agent(fingerprint),
        "x-amzn-codewhisperer-optout": "true",
        "x-amzn-kiro-agent-mode": "vibe",
        "amz-sdk-invocation-id": str(uuid.uuid4()),
        "amz-sdk-request": "attempt=1; max=3",
    }


def _build_user_agent(fingerprint: str) -> str:
    """
    Build the full User-Agent string identifying the client as Kiro IDE.

    Args:
        fingerprint: Client fingerprint from the auth manager

    Returns:
        User-Agent header value
    """
    return (
        f"aws-sdk-js/1.0.27 ua/2.1 os/win32#10.0.19044 lang/js "
        f"md/nodejs#22.21.1 api/codewhispererstreaming#1.0.27 m/E "
        f"KiroIDE-0.7.45-{fingerprint}"
    )


def _build_amz_user_agent(fingerprint: str) -> str:
    """
    Build the short x-amz-user-agent string.

    Args:
        fingerprint: Client fingerprint from the auth manager

    Returns:
        x-amz-user-agent header value
    """
    return f"aws-sdk-js/1.0.27 KiroIDE-0.7.45-{fingerprint}"


def get_kiro_mcp_headers(auth_manager: "KiroAuthManager", token: str) -> dict:
    """
    Builds headers for Kiro MCP API requests (JSON-RPC endpoint).

    Differs from get_kiro_headers() in two important ways:
    - Content-Type is "application/json" (JSON-RPC), not "application/x-amz-json-1.0"
    - No x-amz-target header (that is specific to the streaming chat service)

    The User-Agent and x-amz-user-agent headers are REQUIRED: without them the
    MCP endpoint rejects the request with HTTP 403
    "User is not authorized to make this call." even when the token and
    profileArn are valid.

    Args:
        auth_manager: Authentication manager for obtaining fingerprint
        token: Access token for authorization

    Returns:
        Dictionary with headers for the MCP HTTP request
    """
    fingerprint = auth_manager.fingerprint

    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": _build_user_agent(fingerprint),
        "x-amz-user-agent": _build_amz_user_agent(fingerprint),
        "x-amzn-codewhisperer-optout": "false",
    }


def generate_completion_id() -> str:
    """
    Generates a unique ID for chat completion.
    
    Returns:
        ID in format "chatcmpl-{uuid_hex}"
    """
    return f"chatcmpl-{uuid.uuid4().hex}"


def generate_conversation_id() -> str:
    """
    Generates a random conversation ID for the Kiro API payload.

    Kiro's `conversationId` field is populated fresh on every request.
    Upstream prompt-cache reuse is keyed on the reconstructed prompt content
    (system prompt, history, tool definitions), not on this identifier, so a
    new value per request carries no caching cost.

    Note:
        This is deliberately NOT a stable per-conversation identifier. A prior
        implementation derived a SHA-256 hash from message history, documented
        as being "for truncation recovery", but no call site ever passed
        messages and no consumer ever read the result, so the branch was
        unreachable. It was removed rather than wired up, because truncation
        recovery does not reference a conversation ID at all.

    Returns:
        Random UUID4 string
    """
    return str(uuid.uuid4())


def generate_tool_call_id() -> str:
    """
    Generates a unique ID for tool call.
    
    Returns:
        ID in format "call_{uuid_hex[:8]}"
    """
    return f"call_{uuid.uuid4().hex[:8]}"