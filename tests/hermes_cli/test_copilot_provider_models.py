"""Regression tests for the GitHub Copilot provider model catalog."""

from unittest.mock import patch

from hermes_cli.models import provider_model_ids


class TestCopilotProviderModels:
    def test_copilot_curated_fallback_includes_gpt_55(self):
        """When the live Copilot catalog is unavailable, gpt-5.5 stays selectable."""
        with patch("hermes_cli.models._fetch_github_models", side_effect=RuntimeError("offline")):
            out = provider_model_ids("copilot")

        assert "gpt-5.5" in out

    def test_copilot_live_catalog_still_wins(self):
        """Live Copilot catalogs should override the curated fallback."""
        with patch("hermes_cli.models._fetch_github_models", return_value=["gpt-5.5", "gpt-4.1"]):
            out = provider_model_ids("copilot")

        assert out == ["gpt-5.5", "gpt-4.1"]
