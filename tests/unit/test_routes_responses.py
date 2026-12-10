# -*- coding: utf-8 -*-

"""
Tests for the OpenAI Responses API endpoint (/v1/responses).

Tests cover:
- Route registration
- Authentication enforcement
- Request validation
- Error response envelope format
- Input serialization for token estimation
"""

import json

import pytest

from kiro.models_responses import ResponsesRequest
from kiro.routes_responses import (
    _serialize_input_for_tokenizer,
    build_error_response,
)


# ==================================================================================================
# Tests for Route Registration
# ==================================================================================================


class TestResponsesRouteRegistration:
    """Tests that the endpoint is wired into the application."""

    def test_route_is_registered(self, clean_app):
        """
        What it does: Confirms /v1/responses exists in the OpenAPI schema.
        Goal: Codex CLI >= 0.149.1 only speaks this protocol; an unregistered
              route means a hard 404 for every request.
        """
        print("Setup: inspecting OpenAPI schema...")
        spec = clean_app.openapi()

        print(f"Result: paths = {sorted(spec['paths'].keys())}")
        assert "/v1/responses" in spec["paths"]
        assert "post" in spec["paths"]["/v1/responses"]

    def test_existing_routes_still_registered(self, clean_app):
        """
        What it does: Confirms the pre-existing endpoints are untouched.
        Goal: Adding a router must not shadow or displace other APIs.
        """
        print("Setup: inspecting OpenAPI schema...")
        paths = clean_app.openapi()["paths"]

        for path in ("/v1/chat/completions", "/v1/messages", "/v1/models", "/health"):
            assert path in paths, f"{path} disappeared"


# ==================================================================================================
# Tests for Authentication
# ==================================================================================================


class TestResponsesAuthentication:
    """Tests for API key enforcement on /v1/responses."""

    def test_missing_api_key_returns_401(self, test_client):
        """
        What it does: Rejects a request with no Authorization header.
        Goal: The endpoint must not be reachable unauthenticated.
        """
        print("Setup: POST without Authorization header...")
        resp = test_client.post(
            "/v1/responses", json={"model": "gpt-5.6-terra", "input": "hi"}
        )

        print(f"Result: HTTP {resp.status_code}")
        assert resp.status_code == 401

    def test_invalid_api_key_returns_401(self, test_client):
        """
        What it does: Rejects a wrong bearer token.
        Goal: Only the configured PROXY_API_KEY may be used.
        """
        print("Setup: POST with wrong bearer token...")
        resp = test_client.post(
            "/v1/responses",
            json={"model": "gpt-5.6-terra", "input": "hi"},
            headers={"Authorization": "Bearer wrong-key"},
        )

        print(f"Result: HTTP {resp.status_code}")
        assert resp.status_code == 401

    def test_key_without_bearer_prefix_returns_401(self, test_client):
        """
        What it does: Rejects a raw key with no "Bearer " prefix.
        Goal: Matches the strict comparison used by the OpenAI routes.
        """
        print("Setup: POST with bare key...")
        resp = test_client.post(
            "/v1/responses",
            json={"model": "gpt-5.6-terra", "input": "hi"},
            headers={"Authorization": "my-super-secret-password-123"},
        )

        print(f"Result: HTTP {resp.status_code}")
        assert resp.status_code == 401


# ==================================================================================================
# Tests for Request Validation
# ==================================================================================================


class TestResponsesValidation:
    """Tests for request body validation."""

    def test_missing_model_returns_422(self, test_client, auth_headers):
        """
        What it does: Rejects a body with no model field.
        Goal: model is required; a clear 422 beats a confusing upstream error.
        """
        print("Setup: POST without model...")
        resp = test_client.post(
            "/v1/responses", json={"input": "hi"}, headers=auth_headers()
        )

        print(f"Result: HTTP {resp.status_code}")
        assert resp.status_code == 422

    def test_accepts_unknown_extra_fields(self):
        """
        What it does: Parses a request containing client-specific extras.
        Goal: Codex sends prompt_cache_key, client_metadata, text.verbosity, etc.
              Rejecting unknown fields would break it entirely.
        """
        print("Setup: request with Codex-specific extra fields...")
        req = ResponsesRequest(
            model="gpt-5.6-terra",
            input="hi",
            store=False,
            include=["reasoning.encrypted_content"],
            prompt_cache_key="session-abc",
            text={"verbosity": "low"},
            client_metadata={"session_id": "x"},
        )

        print(f"Result: parsed model={req.model}")
        assert req.model == "gpt-5.6-terra"
        assert req.store is False
        assert req.include == ["reasoning.encrypted_content"]

    def test_stream_defaults_to_false(self):
        """
        What it does: Defaults stream to False when omitted.
        Goal: Buffered JSON is the safe default for clients that do not ask for SSE.
        """
        print("Setup: request without stream field...")
        req = ResponsesRequest(model="m", input="hi")
        assert req.stream is False

    def test_input_accepts_string_and_list(self):
        """
        What it does: Accepts both the string shorthand and the item list.
        Goal: Both shapes are valid per the Responses API.
        """
        print("Setup: string input and list input...")
        assert ResponsesRequest(model="m", input="plain").input == "plain"

        req = ResponsesRequest(
            model="m",
            input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}]}],
        )
        assert req.input[0].role == "user"


# ==================================================================================================
# Tests for Error Response Format
# ==================================================================================================


class TestBuildErrorResponse:
    """Tests for the OpenAI-style error envelope."""

    def test_error_envelope_shape(self):
        """
        What it does: Wraps errors in the OpenAI {"error": {...}} envelope.
        Goal: Clients parse error.message; a bare string would break them.
        """
        print("Setup: building a 503 error response...")
        resp = build_error_response(503, "Account unavailable")
        body = json.loads(resp.body)

        print(f"Result: {body}")
        assert resp.status_code == 503
        assert body["error"]["message"] == "Account unavailable"
        assert body["error"]["type"] == "api_error"
        assert body["error"]["code"] is None

    def test_custom_error_type(self):
        """
        What it does: Honors an explicit error type.
        Goal: Conversion failures must surface as invalid_request_error, not api_error.
        """
        print("Setup: invalid_request_error...")
        resp = build_error_response(400, "no messages", "invalid_request_error")
        body = json.loads(resp.body)

        assert resp.status_code == 400
        assert body["error"]["type"] == "invalid_request_error"

    def test_preserves_status_code(self):
        """
        What it does: Passes the HTTP status through unchanged.
        Goal: Upstream status codes must not be flattened to 500.
        """
        print("Setup: several status codes...")
        for code in (400, 401, 429, 500, 503):
            assert build_error_response(code, "x").status_code == code


# ==================================================================================================
# Tests for Token Estimation Input Serialization
# ==================================================================================================


class TestSerializeInputForTokenizer:
    """Tests for converting request input into tokenizer-friendly dicts."""

    def test_serializes_string_input(self):
        """
        What it does: Wraps string input as a single user message.
        Goal: The tokenizer expects message dicts, not a bare string.
        """
        print("Setup: string input...")
        items = _serialize_input_for_tokenizer(ResponsesRequest(model="m", input="hello"))

        print(f"Result: {items}")
        assert items == [{"role": "user", "content": "hello"}]

    def test_serializes_item_list_to_dicts(self):
        """
        What it does: Converts Pydantic items into plain dicts.
        Goal: estimate_request_tokens() cannot introspect Pydantic models.
        """
        print("Setup: message item list...")
        req = ResponsesRequest(
            model="m",
            input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        )
        items = _serialize_input_for_tokenizer(req)

        print(f"Result: {items}")
        assert isinstance(items[0], dict)
        assert items[0]["role"] == "user"

    def test_handles_none_input(self):
        """
        What it does: Returns an empty list when input is absent.
        Goal: Token estimation must not crash on a minimal request.
        """
        print("Setup: request with no input...")
        assert _serialize_input_for_tokenizer(ResponsesRequest(model="m")) == []

    def test_excludes_none_fields(self):
        """
        What it does: Drops None-valued keys during serialization.
        Goal: Keeps the estimated payload close to what is actually sent.
        """
        print("Setup: item with mostly unset fields...")
        req = ResponsesRequest(
            model="m",
            input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}]}],
        )
        item = _serialize_input_for_tokenizer(req)[0]

        print(f"Result keys: {sorted(item.keys())}")
        assert "name" not in item
        assert "call_id" not in item
