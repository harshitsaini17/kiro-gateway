"""
Per-model capability registry.

Some Kiro models reject gateway-side prompt augmentation that works fine on
others. Rather than scattering model-specific ``if`` branches through the
converters, this module centralizes those quirks behind capability predicates
so that new models only require a registry entry.

Currently tracked capabilities:
    - Fake reasoning (thinking tag injection) compatibility

Background - why a registry is needed:
    The gateway implements "extended thinking" by injecting
    ``<thinking_mode>``/``<max_thinking_length>``/``<thinking_instruction>``
    tags into the user message, plus a system prompt section legitimizing them
    (see ``converters_core.inject_thinking_tags``).

    ``claude-opus-5.5`` refuses that pattern. Kiro returns HTTP 200 with an
    empty body and a refusal in the metadata event::

        {"stopDetails": {"refusal": {"category": "REASONING_EXTRACTION",
          "explanation": "The selected model cannot continue this conversation..."}},
         "stopReason": "CONTENT_FILTERED"}

    The result reaches the client as a valid response with zero content, which
    is indistinguishable from a broken gateway. Skipping injection for such
    models makes them answer normally.
"""

from typing import Optional

from loguru import logger

from kiro.config import FAKE_REASONING_INCOMPATIBLE_MODELS
from kiro.model_resolver import normalize_model_name


def supports_fake_reasoning(model_id: Optional[str]) -> bool:
    """
    Check whether a model tolerates injected thinking tags.

    Model names are normalized before lookup, so client-side spellings such as
    ``claude-opus-5-5`` or ``claude-opus-5.5-20260101`` resolve to the same
    registry entry as ``claude-opus-5.5``.

    Args:
        model_id: Model identifier to check. ``None`` or an empty string means
            the caller has no model context, in which case injection is allowed
            (preserves default gateway behavior).

    Returns:
        True if thinking tags may be injected for this model, False if the
        model is known to refuse them.

    Examples:
        >>> supports_fake_reasoning("claude-opus-5")
        True
        >>> supports_fake_reasoning(None)
        True
        >>> supports_fake_reasoning("claude-opus-5.5")  # in default registry
        False
        >>> supports_fake_reasoning("claude-opus-5-5")  # normalized first
        False
    """
    if not model_id:
        return True

    normalized = normalize_model_name(model_id).lower()

    if normalized in FAKE_REASONING_INCOMPATIBLE_MODELS:
        logger.debug(
            f"Model '{model_id}' (normalized: '{normalized}') rejects injected "
            f"thinking tags - skipping fake reasoning for this request"
        )
        return False

    return True
