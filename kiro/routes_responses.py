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
FastAPI routes for the OpenAI Responses API.

Contains the /v1/responses endpoint, which is the successor to
/v1/chat/completions and the ONLY wire protocol accepted by Codex CLI >= 0.149.1
(that version rejects `wire_api = "chat"`).

Reference: https://platform.openai.com/docs/api-reference/responses
"""

import json
from typing import Any, Dict, List, Optional, Set

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger

from kiro.config import FIRST_TOKEN_MAX_RETRIES, PROFILE_ARN
from kiro.converters_responses import (
    collect_request_tool_definitions,
    extract_custom_tool_names,
    responses_to_kiro,
)
from kiro.http_client import KiroHttpClient
from kiro.models_responses import ResponsesRequest
from kiro.routes_openai import verify_api_key
from kiro.streaming_core import collect_with_retry
from kiro.streaming_responses import (
    collect_responses_response,
    stream_with_first_token_retry_responses,
)
from kiro.utils import generate_conversation_id

try:
    from kiro.debug_logger import debug_logger
except ImportError:
    debug_logger = None


router = APIRouter(tags=["OpenAI Responses API"])


def build_error_response(status_code: int, message: str, error_type: str = "api_error") -> JSONResponse:
    """
    Build an error response in OpenAI Responses API format.

    Args:
        status_code: HTTP status code
        message: Human-readable error message
        error_type: OpenAI error type identifier

    Returns:
        JSONResponse with the standard OpenAI error envelope
    """
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type, "code": None}},
    )


def _serialize_input_for_tokenizer(request_data: ResponsesRequest) -> List[Dict[str, Any]]:
    """
    Serialize request input items into plain dicts for token estimation.

    Args:
        request_data: Parsed Responses API request

    Returns:
        List of dicts suitable for estimate_request_tokens()
    """
    raw_input = request_data.input

    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]

    items: List[Dict[str, Any]] = []
    for item in raw_input or []:
        if hasattr(item, "model_dump"):
            items.append(item.model_dump(exclude_none=True))
        elif isinstance(item, dict):
            items.append(item)

    return items


@router.post("/v1/responses", dependencies=[Depends(verify_api_key)])
async def responses(request: Request, request_data: ResponsesRequest):
    """
    OpenAI Responses API endpoint.

    Accepts requests in Responses API format, translates them to the Kiro API,
    and streams results back as Responses API SSE events (or a single JSON
    object when stream=False).

    Required headers:
    - Authorization: Bearer {PROXY_API_KEY}
    - Content-Type: application/json

    Args:
        request: FastAPI Request for accessing app.state
        request_data: Parsed Responses API request body

    Returns:
        StreamingResponse for streaming mode (SSE)
        JSONResponse for non-streaming mode
    """
    logger.info(
        f"Request to /v1/responses (model={request_data.model}, stream={request_data.stream})"
    )

    input_for_tokenizer = _serialize_input_for_tokenizer(request_data)
    tools_for_tokenizer = request_data.tools or None
    instructions_for_tokenizer = request_data.instructions

    # Freeform ("custom") tools must be echoed back as custom_tool_call items,
    # not function_call items, or the client rejects the payload.
    custom_tool_names = extract_custom_tool_names(
        collect_request_tool_definitions(request_data)
    )
    if custom_tool_names:
        logger.debug(f"Responses custom (freeform) tools: {sorted(custom_tool_names)}")

    account_manager = request.app.state.account_manager

    if request.app.state.account_system:
        # ==============================================================================
        # ACCOUNT SYSTEM ENABLED: Failover Loop
        # ==============================================================================
        from kiro.account_errors import ErrorType, classify_error

        all_accounts = list(account_manager._accounts.keys())
        max_attempts = len(all_accounts) * 2  # Full circle with margin

        last_error_message: Optional[str] = None
        last_error_status: Optional[int] = None
        tried_accounts: set = set()

        for _attempt in range(max_attempts):
            account = await account_manager.get_next_account(
                request_data.model, exclude_accounts=tried_accounts
            )

            if account is None:
                if len(all_accounts) == 1:
                    return build_error_response(
                        last_error_status or 503,
                        last_error_message or "Account unavailable",
                    )
                detail = "No available accounts for this model."
                if last_error_message:
                    detail += f" Error from last account: {last_error_message}"
                return build_error_response(503, detail)

            tried_accounts.add(account.id)

            auth_manager = account.auth_manager
            model_cache = account.model_cache

            conversation_id = generate_conversation_id()
            profile_arn_for_payload = auth_manager.profile_arn or PROFILE_ARN or ""

            try:
                kiro_payload = responses_to_kiro(
                    request_data, conversation_id, profile_arn_for_payload
                )
            except ValueError as e:
                logger.error(f"Conversion error: {e}")
                return build_error_response(400, str(e), "invalid_request_error")

            try:
                if debug_logger:
                    debug_logger.log_kiro_request_body(
                        json.dumps(kiro_payload, ensure_ascii=False, indent=2).encode("utf-8")
                    )
            except (TypeError, ValueError) as e:
                logger.warning(f"Failed to log Kiro request: {e}")

            url = f"{auth_manager.api_host}/generateAssistantResponse"
            logger.debug(f"Kiro API URL: {url} (account: {account.id})")

            if request_data.stream:
                http_client = KiroHttpClient(auth_manager, shared_client=None)
            else:
                http_client = KiroHttpClient(
                    auth_manager, shared_client=request.app.state.http_client
                )

            try:
                response = await http_client.request_with_retry(
                    "POST", url, kiro_payload, stream=True
                )

                if response.status_code == 200:
                    await account_manager.report_success(account.id, request_data.model)
                    return await _dispatch_success(
                        request_data=request_data,
                        response=response,
                        http_client=http_client,
                        url=url,
                        kiro_payload=kiro_payload,
                        model_cache=model_cache,
                        auth_manager=auth_manager,
                        input_for_tokenizer=input_for_tokenizer,
                        tools_for_tokenizer=tools_for_tokenizer,
                        instructions_for_tokenizer=instructions_for_tokenizer,
                        custom_tool_names=custom_tool_names,
                    )

                # Non-200: classify and decide whether to fail over
                try:
                    error_content = await response.aread()
                except Exception:
                    error_content = b"Unknown error"

                await http_client.close()
                error_text = error_content.decode("utf-8", errors="replace")

                error_reason = None
                try:
                    from kiro.kiro_errors import enhance_kiro_error

                    error_info = enhance_kiro_error(json.loads(error_text))
                    error_reason = error_info.reason
                    last_error_message = error_info.user_message
                except (json.JSONDecodeError, KeyError):
                    last_error_message = error_text
                last_error_status = response.status_code

                error_type = classify_error(response.status_code, error_reason)
                await account_manager.report_failure(
                    account.id,
                    request_data.model,
                    error_type,
                    response.status_code,
                    error_reason,
                )

                if error_type == ErrorType.FATAL:
                    logger.warning(
                        f"HTTP {response.status_code} - POST /v1/responses - "
                        f"{str(last_error_message)[:100]}"
                    )
                    if debug_logger:
                        debug_logger.flush_on_error(response.status_code, last_error_message)
                    return build_error_response(response.status_code, last_error_message)

                if len(all_accounts) == 1:
                    break
                continue

            except HTTPException as e:
                await http_client.close()

                if e.status_code in (502, 504):
                    await account_manager.report_failure(
                        account.id, request_data.model, ErrorType.RECOVERABLE, e.status_code, None
                    )
                    last_error_message = str(e.detail)
                    last_error_status = e.status_code
                    if len(all_accounts) == 1:
                        break
                    logger.warning(
                        f"Network error on account {account.id}, trying next account"
                    )
                    continue

                logger.error(f"HTTP {e.status_code} - POST /v1/responses - {e.detail}")
                if debug_logger:
                    debug_logger.flush_on_error(e.status_code, str(e.detail))
                raise

            except Exception as e:
                await http_client.close()
                logger.error(f"Internal error: {e}", exc_info=True)
                if debug_logger:
                    debug_logger.flush_on_error(500, str(e))
                return build_error_response(500, f"Internal Server Error: {e}")

        # All attempts exhausted
        if len(all_accounts) == 1:
            return build_error_response(
                last_error_status or 503, last_error_message or "Account unavailable"
            )
        detail = "All accounts failed after full circle."
        if last_error_message:
            detail += f" Error from last account: {last_error_message}"
        return build_error_response(503, detail)

    # ==============================================================================
    # LEGACY MODE: Single Account (no failover)
    # ==============================================================================
    account = account_manager.get_first_account()
    if not account.auth_manager:
        logger.error("No initialized accounts available (legacy mode)")
        return build_error_response(503, "No initialized accounts available")

    auth_manager = account.auth_manager
    model_cache = account.model_cache

    conversation_id = generate_conversation_id()
    profile_arn_for_payload = auth_manager.profile_arn or PROFILE_ARN or ""

    try:
        kiro_payload = responses_to_kiro(
            request_data, conversation_id, profile_arn_for_payload
        )
    except ValueError as e:
        logger.error(f"Conversion error: {e}")
        return build_error_response(400, str(e), "invalid_request_error")

    try:
        if debug_logger:
            debug_logger.log_kiro_request_body(
                json.dumps(kiro_payload, ensure_ascii=False, indent=2).encode("utf-8")
            )
    except (TypeError, ValueError) as e:
        logger.warning(f"Failed to log Kiro request: {e}")

    url = f"{auth_manager.api_host}/generateAssistantResponse"
    logger.debug(f"Kiro API URL: {url}")

    if request_data.stream:
        http_client = KiroHttpClient(auth_manager, shared_client=None)
    else:
        http_client = KiroHttpClient(
            auth_manager, shared_client=request.app.state.http_client
        )

    try:
        response = await http_client.request_with_retry(
            "POST", url, kiro_payload, stream=True
        )

        if response.status_code != 200:
            try:
                error_content = await response.aread()
            except Exception:
                error_content = b"Unknown error"

            await http_client.close()
            error_text = error_content.decode("utf-8", errors="replace")

            error_message = error_text
            try:
                from kiro.kiro_errors import enhance_kiro_error

                error_info = enhance_kiro_error(json.loads(error_text))
                error_message = error_info.user_message
                logger.debug(
                    f"Original Kiro error: {error_info.original_message} "
                    f"(reason: {error_info.reason})"
                )
            except (json.JSONDecodeError, KeyError):
                pass

            logger.warning(
                f"HTTP {response.status_code} - POST /v1/responses - {error_message[:100]}"
            )
            if debug_logger:
                debug_logger.flush_on_error(response.status_code, error_message)

            return build_error_response(response.status_code, error_message)

        return await _dispatch_success(
            request_data=request_data,
            response=response,
            http_client=http_client,
            url=url,
            kiro_payload=kiro_payload,
            model_cache=model_cache,
            auth_manager=auth_manager,
            input_for_tokenizer=input_for_tokenizer,
            tools_for_tokenizer=tools_for_tokenizer,
            instructions_for_tokenizer=instructions_for_tokenizer,
            custom_tool_names=custom_tool_names,
        )

    except HTTPException as e:
        await http_client.close()
        if e.status_code in (502, 504):
            logger.warning("Network error (legacy mode, no failover available)")
        logger.error(f"HTTP {e.status_code} - POST /v1/responses - {e.detail}")
        if debug_logger:
            debug_logger.flush_on_error(e.status_code, str(e.detail))
        raise

    except Exception as e:
        await http_client.close()
        logger.error(f"Internal error: {e}", exc_info=True)
        if debug_logger:
            debug_logger.flush_on_error(500, str(e))
        return build_error_response(500, f"Internal Server Error: {e}")


async def _dispatch_success(
    *,
    request_data: ResponsesRequest,
    response,
    http_client: KiroHttpClient,
    url: str,
    kiro_payload: dict,
    model_cache,
    auth_manager,
    input_for_tokenizer: List[Dict[str, Any]],
    tools_for_tokenizer: Optional[list],
    instructions_for_tokenizer: Optional[str],
    custom_tool_names: Optional[Set[str]] = None,
):
    """
    Handle a successful upstream response in either streaming or buffered mode.

    Shared by the account-system and legacy code paths so both behave identically.

    Args:
        request_data: Parsed Responses API request
        response: Successful (HTTP 200) upstream response
        http_client: Client that issued the request (closed when finished)
        url: Upstream URL, reused for retries
        kiro_payload: Payload to resend on retry
        model_cache: Model cache for token limit lookups
        auth_manager: Authentication manager
        input_for_tokenizer: Serialized input items for token estimation
        tools_for_tokenizer: Tool definitions for token estimation
        instructions_for_tokenizer: Instructions for token estimation

    Returns:
        StreamingResponse (SSE) or JSONResponse
    """

    async def make_retry_request():
        return await http_client.request_with_retry("POST", url, kiro_payload, stream=True)

    if request_data.stream:

        async def stream_wrapper():
            streaming_error = None
            client_disconnected = False
            try:
                async for chunk in stream_with_first_token_retry_responses(
                    make_request=make_retry_request,
                    model=request_data.model,
                    model_cache=model_cache,
                    auth_manager=auth_manager,
                    initial_response=response,
                    request_input=input_for_tokenizer,
                    request_tools=tools_for_tokenizer,
                    request_instructions=instructions_for_tokenizer,
                    custom_tool_names=custom_tool_names,
                ):
                    yield chunk
            except GeneratorExit:
                client_disconnected = True
                logger.debug("Client disconnected during streaming (GeneratorExit in routes)")
            except Exception as e:
                streaming_error = e
                try:
                    yield (
                        "event: error\n"
                        f'data: {json.dumps({"error": {"message": str(e), "type": "api_error"}})}\n\n'
                    )
                except Exception:
                    pass
            finally:
                await http_client.close()
                if streaming_error:
                    error_type = type(streaming_error).__name__
                    error_msg = str(streaming_error) or "(empty message)"
                    logger.error(
                        f"HTTP 500 - POST /v1/responses (streaming) - "
                        f"[{error_type}] {error_msg[:100]}"
                    )
                elif client_disconnected:
                    logger.info("HTTP 200 - POST /v1/responses (streaming) - client disconnected")
                else:
                    logger.info("HTTP 200 - POST /v1/responses (streaming) - completed")

                if debug_logger:
                    if streaming_error:
                        debug_logger.flush_on_error(500, str(streaming_error))
                    else:
                        debug_logger.discard_buffers()

        return StreamingResponse(
            stream_wrapper(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    async def collect_fn(resp):
        return await collect_responses_response(
            resp,
            request_data.model,
            model_cache,
            auth_manager,
            request_input=input_for_tokenizer,
            request_tools=tools_for_tokenizer,
            request_instructions=instructions_for_tokenizer,
            custom_tool_names=custom_tool_names,
        )

    responses_response = await collect_with_retry(
        make_request=make_retry_request,
        collect_fn=collect_fn,
        max_retries=FIRST_TOKEN_MAX_RETRIES,
    )

    try:
        await response.aclose()
    except Exception:
        pass
    await http_client.close()

    logger.info("HTTP 200 - POST /v1/responses (non-streaming) - completed")
    if debug_logger:
        debug_logger.discard_buffers()

    return JSONResponse(content=responses_response)
