# -*- coding: utf-8 -*-

"""
Unit tests for utils module (kiro/utils.py).

Tests:
- Machine fingerprint generation (get_machine_fingerprint) including failure fallback
- Kiro streaming chat headers (get_kiro_headers)
- Kiro MCP JSON-RPC headers (get_kiro_mcp_headers)
- Shared User-Agent builders (_build_user_agent, _build_amz_user_agent)
- ID generators (generate_completion_id, generate_conversation_id, generate_tool_call_id)
- generate_conversation_id() contract: takes no arguments and returns a random UUID4
"""

import hashlib
import inspect
import re
import uuid
from unittest.mock import MagicMock, patch

import pytest

from kiro.utils import (
    _build_amz_user_agent,
    _build_user_agent,
    generate_completion_id,
    generate_conversation_id,
    generate_tool_call_id,
    get_kiro_headers,
    get_kiro_mcp_headers,
    get_machine_fingerprint,
)


@pytest.fixture
def mock_auth_manager():
    """Minimal auth manager exposing only the fingerprint property used by header builders."""
    manager = MagicMock()
    manager.fingerprint = "a" * 64
    return manager


class TestGetMachineFingerprint:
    """Tests for get_machine_fingerprint function."""

    def test_returns_sha256_of_hostname_username_suffix(self):
        """
        What it does: Verifies the fingerprint is sha256("{hostname}-{username}-kiro-gateway").
        Purpose: Lock in the exact hashing contract so User-Agent values stay reproducible.
        """
        with patch("socket.gethostname", return_value="host1"), \
             patch("getpass.getuser", return_value="user1"):
            result = get_machine_fingerprint()

        expected = hashlib.sha256(b"host1-user1-kiro-gateway").hexdigest()
        assert result == expected

    def test_returns_64_char_lowercase_hex(self):
        """
        What it does: Checks the fingerprint shape is a 64-char lowercase hex digest.
        Purpose: The value is interpolated into headers, so its shape must be stable.
        """
        result = get_machine_fingerprint()
        assert re.fullmatch(r"[0-9a-f]{64}", result), f"Unexpected shape: {result}"

    def test_is_deterministic_across_calls(self):
        """
        What it does: Calls the function twice and compares results.
        Purpose: A fingerprint that changed per call would vary request headers needlessly.
        """
        assert get_machine_fingerprint() == get_machine_fingerprint()

    def test_falls_back_to_default_when_hostname_raises(self):
        """
        What it does: Forces socket.gethostname to raise and checks the documented fallback.
        Purpose: Fingerprinting must never crash request building on restricted hosts.
        """
        with patch("socket.gethostname", side_effect=OSError("no hostname")):
            result = get_machine_fingerprint()

        assert result == hashlib.sha256(b"default-kiro-gateway").hexdigest()

    def test_falls_back_to_default_when_getuser_raises(self):
        """
        What it does: Forces getpass.getuser to raise and checks the fallback digest.
        Purpose: getuser() fails in containers without passwd entries; cover that path too.
        """
        with patch("socket.gethostname", return_value="host1"), \
             patch("getpass.getuser", side_effect=KeyError("no user")):
            result = get_machine_fingerprint()

        assert result == hashlib.sha256(b"default-kiro-gateway").hexdigest()

    def test_handles_unicode_hostname_and_username(self):
        """
        What it does: Uses non-ASCII hostname/username values.
        Purpose: .encode() defaults to UTF-8; ensure no UnicodeEncodeError and correct digest.
        """
        with patch("socket.gethostname", return_value="хост"), \
             patch("getpass.getuser", return_value="пользователь"):
            result = get_machine_fingerprint()

        expected = hashlib.sha256("хост-пользователь-kiro-gateway".encode()).hexdigest()
        assert result == expected


class TestUserAgentBuilders:
    """Tests for _build_user_agent and _build_amz_user_agent."""

    def test_full_user_agent_embeds_fingerprint(self):
        """
        What it does: Checks the fingerprint appears in the KiroIDE version segment.
        Purpose: Kiro identifies installations via this segment.
        """
        result = _build_user_agent("FP123")
        assert "KiroIDE-0.7.45-FP123" in result

    def test_full_user_agent_exact_value(self):
        """
        What it does: Asserts the complete User-Agent string, including single-spaced joins.
        Purpose: The string is built from adjacent f-strings; this catches lost/doubled spaces.
        """
        result = _build_user_agent("FP")
        assert result == (
            "aws-sdk-js/1.0.27 ua/2.1 os/win32#10.0.19044 lang/js "
            "md/nodejs#22.21.1 api/codewhispererstreaming#1.0.27 m/E "
            "KiroIDE-0.7.45-FP"
        )

    def test_full_user_agent_has_no_double_spaces(self):
        """
        What it does: Scans for accidental double spaces from concatenated f-strings.
        Purpose: Regression guard for the multi-line string refactor.
        """
        assert "  " not in _build_user_agent("FP")

    def test_amz_user_agent_exact_value(self):
        """
        What it does: Asserts the short x-amz-user-agent form.
        Purpose: MCP rejects requests when this header is malformed or missing.
        """
        assert _build_amz_user_agent("FP") == "aws-sdk-js/1.0.27 KiroIDE-0.7.45-FP"

    def test_builders_agree_on_kiro_ide_segment(self):
        """
        What it does: Confirms both builders emit the same KiroIDE-<version>-<fp> segment.
        Purpose: Version drift between the two headers looks inconsistent to the service.
        """
        segment = "KiroIDE-0.7.45-FP"
        assert segment in _build_user_agent("FP")
        assert segment in _build_amz_user_agent("FP")

    def test_empty_fingerprint_does_not_crash(self):
        """
        What it does: Passes an empty fingerprint.
        Purpose: Builders are pure formatters; they must not validate or raise.
        """
        assert _build_user_agent("").endswith("KiroIDE-0.7.45-")
        assert _build_amz_user_agent("").endswith("KiroIDE-0.7.45-")


class TestGetKiroHeaders:
    """Tests for get_kiro_headers function."""

    def test_authorization_uses_bearer_token(self, mock_auth_manager):
        """
        What it does: Checks the Authorization header format.
        Purpose: Kiro requires the Bearer prefix.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok123")
        assert headers["Authorization"] == "Bearer tok123"

    def test_content_type_is_amz_json(self, mock_auth_manager):
        """
        What it does: Verifies the Smithy RPC content type.
        Purpose: The chat endpoint speaks application/x-amz-json-1.0, not plain JSON.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        assert headers["Content-Type"] == "application/x-amz-json-1.0"

    def test_includes_generate_assistant_response_target(self, mock_auth_manager):
        """
        What it does: Checks x-amz-target names the streaming chat operation.
        Purpose: Smithy routes on this header; a wrong value yields opaque 400s.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        assert headers["x-amz-target"] == (
            "AmazonCodeWhispererStreamingService.GenerateAssistantResponse"
        )

    def test_user_agents_come_from_shared_builders(self, mock_auth_manager):
        """
        What it does: Compares header values against the builder outputs.
        Purpose: Ensure the refactor kept get_kiro_headers wired to the shared builders.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        fingerprint = mock_auth_manager.fingerprint
        assert headers["User-Agent"] == _build_user_agent(fingerprint)
        assert headers["x-amz-user-agent"] == _build_amz_user_agent(fingerprint)

    def test_optout_is_true_for_chat(self, mock_auth_manager):
        """
        What it does: Checks the telemetry opt-out flag for the chat endpoint.
        Purpose: Chat opts out ("true"); this differs from MCP and must not regress.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        assert headers["x-amzn-codewhisperer-optout"] == "true"

    def test_agent_mode_is_vibe(self, mock_auth_manager):
        """
        What it does: Checks the kiro agent mode header.
        Purpose: Documents the mode the gateway impersonates.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        assert headers["x-amzn-kiro-agent-mode"] == "vibe"

    def test_sdk_request_declares_retry_budget(self, mock_auth_manager):
        """
        What it does: Checks the amz-sdk-request retry descriptor.
        Purpose: Mirrors the real SDK's attempt/max format.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        assert headers["amz-sdk-request"] == "attempt=1; max=3"

    def test_invocation_id_is_valid_uuid(self, mock_auth_manager):
        """
        What it does: Parses amz-sdk-invocation-id as a UUID.
        Purpose: Malformed values could be rejected by the service.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        uuid.UUID(headers["amz-sdk-invocation-id"])

    def test_invocation_id_is_unique_per_call(self, mock_auth_manager):
        """
        What it does: Confirms the invocation ID differs between calls.
        Purpose: It is a per-request header; it is NOT prompt content and does not
                 affect upstream prompt caching, but it must be fresh per attempt.
        """
        first = get_kiro_headers(mock_auth_manager, "tok")["amz-sdk-invocation-id"]
        second = get_kiro_headers(mock_auth_manager, "tok")["amz-sdk-invocation-id"]
        assert first != second

    def test_returns_exact_header_key_set(self, mock_auth_manager):
        """
        What it does: Asserts the full set of header names.
        Purpose: Catches accidental additions/removals of headers.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        assert set(headers) == {
            "Authorization",
            "Content-Type",
            "x-amz-target",
            "User-Agent",
            "x-amz-user-agent",
            "x-amzn-codewhisperer-optout",
            "x-amzn-kiro-agent-mode",
            "amz-sdk-invocation-id",
            "amz-sdk-request",
        }

    def test_all_values_are_strings(self, mock_auth_manager):
        """
        What it does: Verifies every header value is a str.
        Purpose: httpx rejects non-string header values at request time.
        """
        headers = get_kiro_headers(mock_auth_manager, "tok")
        assert all(isinstance(value, str) for value in headers.values())

    def test_empty_token_still_produces_bearer_prefix(self, mock_auth_manager):
        """
        What it does: Passes an empty token.
        Purpose: The builder does not validate tokens; auth failure surfaces upstream.
        """
        headers = get_kiro_headers(mock_auth_manager, "")
        assert headers["Authorization"] == "Bearer "


class TestGetKiroMcpHeaders:
    """Tests for get_kiro_mcp_headers function."""

    def test_content_type_is_plain_json(self, mock_auth_manager):
        """
        What it does: Verifies MCP uses application/json.
        Purpose: The MCP endpoint is JSON-RPC, unlike the Smithy chat endpoint.
        """
        headers = get_kiro_mcp_headers(mock_auth_manager, "tok")
        assert headers["Content-Type"] == "application/json"

    def test_omits_amz_target(self, mock_auth_manager):
        """
        What it does: Ensures x-amz-target is absent.
        Purpose: That header is specific to the streaming chat service.
        """
        headers = get_kiro_mcp_headers(mock_auth_manager, "tok")
        assert "x-amz-target" not in headers

    def test_includes_required_user_agent_headers(self, mock_auth_manager):
        """
        What it does: Confirms both User-Agent headers are present and correct.
        Purpose: Without them MCP returns 403 "User is not authorized to make this call."
                 even with a valid token and profileArn.
        """
        headers = get_kiro_mcp_headers(mock_auth_manager, "tok")
        fingerprint = mock_auth_manager.fingerprint
        assert headers["User-Agent"] == _build_user_agent(fingerprint)
        assert headers["x-amz-user-agent"] == _build_amz_user_agent(fingerprint)

    def test_optout_is_false_for_mcp(self, mock_auth_manager):
        """
        What it does: Checks the MCP telemetry opt-out value.
        Purpose: MCP sends "false" while chat sends "true"; the asymmetry is intentional.
        """
        headers = get_kiro_mcp_headers(mock_auth_manager, "tok")
        assert headers["x-amzn-codewhisperer-optout"] == "false"

    def test_differs_from_chat_optout(self, mock_auth_manager):
        """
        What it does: Directly contrasts the opt-out value across both header builders.
        Purpose: Guards against someone "fixing" the inconsistency and breaking MCP.
        """
        chat = get_kiro_headers(mock_auth_manager, "tok")
        mcp = get_kiro_mcp_headers(mock_auth_manager, "tok")
        assert chat["x-amzn-codewhisperer-optout"] == "true"
        assert mcp["x-amzn-codewhisperer-optout"] == "false"

    def test_returns_exact_header_key_set(self, mock_auth_manager):
        """
        What it does: Asserts the full MCP header name set.
        Purpose: MCP is sensitive to extra/missing headers.
        """
        headers = get_kiro_mcp_headers(mock_auth_manager, "tok")
        assert set(headers) == {
            "Authorization",
            "Content-Type",
            "User-Agent",
            "x-amz-user-agent",
            "x-amzn-codewhisperer-optout",
        }

    def test_contains_no_per_request_random_values(self, mock_auth_manager):
        """
        What it does: Calls twice and compares the full header dicts.
        Purpose: Unlike chat headers, MCP headers carry no invocation ID, so two calls
                 with identical inputs must be byte-identical.
        """
        first = get_kiro_mcp_headers(mock_auth_manager, "tok")
        second = get_kiro_mcp_headers(mock_auth_manager, "tok")
        assert first == second

    def test_authorization_uses_bearer_token(self, mock_auth_manager):
        """
        What it does: Checks the Authorization header format for MCP.
        Purpose: Same Bearer scheme as the chat endpoint.
        """
        headers = get_kiro_mcp_headers(mock_auth_manager, "tok999")
        assert headers["Authorization"] == "Bearer tok999"


class TestGenerateCompletionId:
    """Tests for generate_completion_id function."""

    def test_has_chatcmpl_prefix_and_hex_body(self):
        """
        What it does: Validates the "chatcmpl-<32 hex>" shape.
        Purpose: OpenAI clients expect this prefix on completion IDs.
        """
        result = generate_completion_id()
        assert re.fullmatch(r"chatcmpl-[0-9a-f]{32}", result), result

    def test_is_unique_across_calls(self):
        """
        What it does: Generates many IDs and checks for collisions.
        Purpose: Duplicate completion IDs would confuse clients correlating responses.
        """
        ids = {generate_completion_id() for _ in range(100)}
        assert len(ids) == 100


class TestGenerateConversationId:
    """Tests for generate_conversation_id function."""

    def test_accepts_no_arguments(self):
        """
        What it does: Inspects the signature to confirm zero parameters.
        Purpose: The old `messages` parameter was dead code (no call site ever passed it)
                 and was removed; this locks in the narrowed contract.
        """
        assert list(inspect.signature(generate_conversation_id).parameters) == []

    def test_rejects_positional_argument(self):
        """
        What it does: Attempts the removed call form with a messages list.
        Purpose: Fails loudly rather than silently ignoring a caller's messages,
                 which is what made the previous dead branch so misleading.
        """
        with pytest.raises(TypeError):
            generate_conversation_id([{"role": "user", "content": "Hello"}])

    def test_returns_parseable_uuid(self):
        """
        What it does: Parses the result with uuid.UUID.
        Purpose: The payload field must contain a well-formed identifier.
        """
        uuid.UUID(generate_conversation_id())

    def test_returns_uuid_version_4(self):
        """
        What it does: Checks the UUID version field.
        Purpose: Documents that the ID is random, not content-derived.
        """
        assert uuid.UUID(generate_conversation_id()).version == 4

    def test_is_not_legacy_16_char_hash(self):
        """
        What it does: Asserts the value is not the old 16-char sha256 prefix.
        Purpose: Regression guard proving the hash-based branch is gone.
        """
        result = generate_conversation_id()
        assert len(result) == 36
        assert not re.fullmatch(r"[0-9a-f]{16}", result)

    def test_is_unique_across_calls(self):
        """
        What it does: Generates many IDs and checks for collisions.
        Purpose: Confirms per-request randomness. This costs nothing for upstream prompt
                 caching, which keys on reconstructed prompt content rather than on
                 conversationId.
        """
        ids = {generate_conversation_id() for _ in range(100)}
        assert len(ids) == 100


class TestGenerateToolCallId:
    """Tests for generate_tool_call_id function."""

    def test_has_call_prefix_and_8_hex_chars(self):
        """
        What it does: Validates the "call_<8 hex>" shape.
        Purpose: Tool call IDs are correlated between requests and responses.
        """
        result = generate_tool_call_id()
        assert re.fullmatch(r"call_[0-9a-f]{8}", result), result

    def test_is_unique_across_calls(self):
        """
        What it does: Generates many IDs and checks for collisions.
        Purpose: 8 hex chars is only 32 bits, so verify no trivial repetition.
        """
        ids = {generate_tool_call_id() for _ in range(100)}
        assert len(ids) == 100
