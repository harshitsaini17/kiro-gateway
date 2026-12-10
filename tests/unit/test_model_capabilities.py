"""
Tests for kiro/model_capabilities.py - per-model capability registry.

These tests cover the fake reasoning compatibility check that prevents the
gateway from injecting thinking tags into models which refuse them.

Background:
    claude-opus-5.5 refuses injected <thinking_mode> tags. Kiro responds with
    HTTP 200, an empty body, and a refusal in the metadata event:
        {"stopDetails": {"refusal": {"category": "REASONING_EXTRACTION", ...}},
         "stopReason": "CONTENT_FILTERED"}
    The client sees a valid-looking response with zero content, so the gateway
    must skip injection for such models.
"""

from unittest.mock import patch

import pytest

from kiro.model_capabilities import supports_fake_reasoning


# ==================================================================================================
# Default registry behavior
# ==================================================================================================

class TestSupportsFakeReasoningDefaults:
    """Tests for supports_fake_reasoning against the shipped default registry."""

    def test_opus_5_5_rejects_fake_reasoning(self):
        """
        What it does: Verifies claude-opus-5.5 is reported as incompatible.
        Purpose: This is the model that returns CONTENT_FILTERED when thinking
                 tags are injected, so it must be gated out by default.
        """
        print("Action: Checking claude-opus-5.5...")
        result = supports_fake_reasoning("claude-opus-5.5")

        print(f"Comparing: Expected False, Got {result}")
        assert result is False

    @pytest.mark.parametrize("model", ["claude-sonnet-5.5", "claude-sonnet-5-5"])
    def test_sonnet_5_5_rejects_fake_reasoning(self, model):
        """
        What it does: Verifies claude-sonnet-5.5 (any spelling) is incompatible.
        Purpose: With injected tags sonnet-5.5 often ends the turn with only a
                 thinking block and no answer text, so it is gated by default.
        """
        print(f"Action: Checking {model}...")
        result = supports_fake_reasoning(model)

        print(f"Comparing: Expected False, Got {result}")
        assert result is False

    def test_sonnet_5_is_not_confused_with_sonnet_5_5(self):
        """
        What it does: Verifies claude-sonnet-5 keeps fake reasoning.
        Purpose: Guard against the sonnet-5.5 entry matching sonnet-5.
        """
        print("Action: Comparing sonnet-5 against sonnet-5.5...")
        assert supports_fake_reasoning("claude-sonnet-5") is True
        assert supports_fake_reasoning("claude-sonnet-5.5") is False

    @pytest.mark.parametrize("model", [
        "claude-opus-5",
        "claude-opus-4.8",
        "claude-opus-4.5",
        "claude-sonnet-5",
        "claude-sonnet-4.5",
        "claude-haiku-4.5",
        "auto",
        "gpt-5.6-sol",
        "deepseek-3.2",
    ])
    def test_other_models_support_fake_reasoning(self, model):
        """
        What it does: Verifies that unaffected models are left alone.
        Purpose: The gate must be surgical - only opus-5.5 loses fake reasoning.
        """
        print(f"Action: Checking {model}...")
        result = supports_fake_reasoning(model)

        print(f"Comparing: Expected True, Got {result}")
        assert result is True

    def test_opus_5_is_not_confused_with_opus_5_5(self):
        """
        What it does: Verifies claude-opus-5 is not matched by the opus-5.5 entry.
        Purpose: Guard against prefix/substring matching bugs - opus-5 works fine
                 with fake reasoning and must keep it.
        """
        print("Action: Comparing opus-5 against opus-5.5...")
        assert supports_fake_reasoning("claude-opus-5") is True
        assert supports_fake_reasoning("claude-opus-5.5") is False


# ==================================================================================================
# Name normalization
# ==================================================================================================

class TestSupportsFakeReasoningNormalization:
    """Tests that client-side model spellings are normalized before lookup."""

    @pytest.mark.parametrize("model", [
        "claude-opus-5-5",              # dash form (Anthropic SDK style)
        "claude-opus-5.5",              # canonical Kiro form
        "CLAUDE-OPUS-5.5",              # uppercase
        "Claude-Opus-5-5",              # mixed case, dash form
        "claude-opus-5-5-20260101",     # dated form
        "claude-opus-5-5-latest",       # latest suffix
        "claude-5.5-opus-high",         # inverted form with effort suffix
        "claude-opus-5.5[1m]",          # context window suffix
    ])
    def test_normalized_spellings_are_detected(self, model):
        """
        What it does: Verifies every known spelling of opus-5.5 is gated.
        Purpose: Clients send many spellings; missing one silently reintroduces
                 the empty-response bug for that spelling.
        """
        print(f"Action: Checking spelling {model!r}...")
        result = supports_fake_reasoning(model)

        print(f"Comparing: Expected False, Got {result}")
        assert result is False


# ==================================================================================================
# Edge cases
# ==================================================================================================

class TestSupportsFakeReasoningEdgeCases:
    """Tests for None, empty, and unusual inputs."""

    @pytest.mark.parametrize("value", [None, ""])
    def test_missing_model_id_defaults_to_supported(self, value):
        """
        What it does: Verifies no model context means injection stays allowed.
        Purpose: Preserves existing default behavior for callers without a model.
        """
        print(f"Action: Checking falsy model_id {value!r}...")
        result = supports_fake_reasoning(value)

        print(f"Comparing: Expected True, Got {result}")
        assert result is True

    def test_unknown_model_defaults_to_supported(self):
        """
        What it does: Verifies unknown models are allowed to use fake reasoning.
        Purpose: The gateway is not a gatekeeper - unknown models pass through
                 with default behavior rather than silently losing features.
        """
        print("Action: Checking an unknown model name...")
        result = supports_fake_reasoning("some-future-model-9.9")

        print(f"Comparing: Expected True, Got {result}")
        assert result is True

    def test_whitespace_only_model_is_treated_as_supported(self):
        """
        What it does: Verifies a whitespace-only name does not crash the check.
        Purpose: Malformed input must not raise, it should fall back to default.
        """
        print("Action: Checking whitespace-only model name...")
        result = supports_fake_reasoning("   ")

        print(f"Comparing: Expected True, Got {result}")
        assert result is True


# ==================================================================================================
# Registry configurability
# ==================================================================================================

class TestRegistryConfigurability:
    """Tests that the incompatible-model registry is driven by config."""

    def test_empty_registry_allows_opus_5_5(self):
        """
        What it does: Verifies an empty registry re-enables injection everywhere.
        Purpose: Users must be able to opt out if Kiro fixes this server-side.
        """
        print("Setup: Patching registry to empty set...")
        with patch('kiro.model_capabilities.FAKE_REASONING_INCOMPATIBLE_MODELS', set()):
            print("Action: Checking claude-opus-5.5...")
            result = supports_fake_reasoning("claude-opus-5.5")

        print(f"Comparing: Expected True, Got {result}")
        assert result is True

    def test_custom_registry_entry_is_respected(self):
        """
        What it does: Verifies arbitrary models can be marked incompatible.
        Purpose: New refusing models should need only a config change, not code.
        """
        print("Setup: Patching registry with a custom model...")
        with patch(
            'kiro.model_capabilities.FAKE_REASONING_INCOMPATIBLE_MODELS',
            {"claude-sonnet-5"}
        ):
            print("Action: Checking sonnet-5 (now listed) and opus-5.5 (now absent)...")
            listed = supports_fake_reasoning("claude-sonnet-5")
            unlisted = supports_fake_reasoning("claude-opus-5.5")

        print(f"Comparing listed: Expected False, Got {listed}")
        assert listed is False

        print(f"Comparing unlisted: Expected True, Got {unlisted}")
        assert unlisted is True

    def test_custom_registry_entry_is_normalized_on_lookup(self):
        """
        What it does: Verifies lookups normalize even for custom entries.
        Purpose: A registry entry in dot form must match dash-form requests.
        """
        print("Setup: Registry containing dot-form name...")
        with patch(
            'kiro.model_capabilities.FAKE_REASONING_INCOMPATIBLE_MODELS',
            {"claude-sonnet-4.5"}
        ):
            print("Action: Requesting the dash-form spelling...")
            result = supports_fake_reasoning("claude-sonnet-4-5")

        print(f"Comparing: Expected False, Got {result}")
        assert result is False
