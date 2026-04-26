"""Regression tests for the native OpenAI provider model catalog."""

from unittest.mock import patch

from hermes_cli.models import provider_model_ids


class TestOpenAIProviderModels:
    def test_openai_curated_fallback_includes_gpt_55(self):
        """When live /v1/models discovery is unavailable, gpt-5.5 stays selectable."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            with patch("hermes_cli.models.fetch_api_models", side_effect=RuntimeError("offline")):
                out = provider_model_ids("openai")

        assert "gpt-5.5" in out

    def test_openai_live_catalog_can_override_curated_fallback(self):
        """Live API catalogs should still win when they return successfully."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            with patch("hermes_cli.models.fetch_api_models", return_value=["gpt-5.5", "gpt-4.1"]):
                out = provider_model_ids("openai")

        assert out == ["gpt-5.5", "gpt-4.1"]
