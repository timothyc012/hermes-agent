import sys

from hermes_cli import main as main_mod


def test_chat_provider_accepts_opencode_go(monkeypatch):
    captured = {}

    def fake_cmd_chat(args):
        captured["provider"] = args.provider
        captured["model"] = args.model
        captured["query"] = args.query

    monkeypatch.setattr(main_mod, "cmd_chat", fake_cmd_chat)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hermes",
            "chat",
            "-q",
            "hello",
            "--provider",
            "opencode-go",
            "-m",
            "glm-5",
            "-Q",
        ],
    )

    main_mod.main()

    assert captured == {
        "provider": "opencode-go",
        "model": "glm-5",
        "query": "hello",
    }
