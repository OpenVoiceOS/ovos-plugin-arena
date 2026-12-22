"""Remote-ref audit reports stale pins without editing the registry."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from arena.cli import main

OLD = "a" * 40
NEW = "b" * 40


def _write_dataset(root, revision=OLD):
    path = root / "datasets" / "intent" / "corpus.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "dataset_id": "corpus",
        "display_name": "Corpus",
        "summary": "A test corpus.",
        "modality": "intent",
        "source": {
            "type": "huggingface",
            "hf_id": "OpenVoiceOS/ovos-intents",
            "revision": revision,
        },
        "reference_fields": {},
        "lang": "en-US",
        "role": "eval",
    }))
    return path


def _write_competitor(root, revision=OLD):
    path = root / "competitors" / "tts" / "fighter.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "competitor_id": "fighter",
        "modality": "tts",
        "plugin": "ovos-tts-plugin-fake",
        "config": {},
        "langs": ["en-US"],
        "model_hf_repo": "OpenVoiceOS/fake-model",
        "model_revision": revision,
    }))
    return path


def _stub_refs(monkeypatch, calls, *, tags, branches):
    class FakeApi:
        def list_repo_refs(self, repo_id, *, repo_type=None, **kwargs):
            calls.append((repo_id, repo_type))
            return SimpleNamespace(
                tags=[SimpleNamespace(name=name, target_commit=sha, ref=f"refs/tags/{name}")
                      for name, sha in tags],
                branches=[SimpleNamespace(name=name, target_commit=sha, ref=f"refs/heads/{name}")
                          for name, sha in branches],
                converts=[],
            )

    monkeypatch.setattr("huggingface_hub.HfApi", lambda: FakeApi())


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="OpenVoiceOS/ovos-plugin-arena#211",
)
def test_audit_reports_newer_dataset_tag_without_moving_pin(tmp_path, monkeypatch, capsys):
    path = _write_dataset(tmp_path)
    before = path.read_text()
    calls = []
    _stub_refs(
        monkeypatch,
        calls,
        tags=[("v6", OLD), ("v6.1", NEW)],
        branches=[("main", NEW)],
    )

    with pytest.raises(SystemExit) as exc:
        main(["audit-registry", "--registry", str(tmp_path)])

    assert exc.value.code == 0
    printed = capsys.readouterr().out
    assert "corpus" in printed
    assert "newer remote tag" in printed
    assert "v6.1" in printed
    assert NEW in printed
    assert calls == [("OpenVoiceOS/ovos-intents", "dataset")]
    assert path.read_text() == before


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="OpenVoiceOS/ovos-plugin-arena#211",
)
def test_audit_reports_model_refs_without_moving_pin(tmp_path, monkeypatch, capsys):
    path = _write_competitor(tmp_path)
    before = path.read_text()
    calls = []
    _stub_refs(
        monkeypatch,
        calls,
        tags=[("v1", OLD), ("v2", NEW)],
        branches=[],
    )

    with pytest.raises(SystemExit) as exc:
        main(["audit-registry", "--registry", str(tmp_path)])

    assert exc.value.code == 0
    printed = capsys.readouterr().out
    assert "fighter" in printed
    assert "newer remote tag" in printed
    assert "v2" in printed
    assert calls == [("OpenVoiceOS/fake-model", "model")]
    assert path.read_text() == before


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="OpenVoiceOS/ovos-plugin-arena#211",
)
def test_audit_leaves_branch_pins_alone(tmp_path, monkeypatch, capsys):
    path = _write_dataset(tmp_path, revision="main")
    before = path.read_text()
    calls = []
    _stub_refs(monkeypatch, calls, tags=[("v6.1", NEW)], branches=[("main", NEW)])

    with pytest.raises(SystemExit) as exc:
        main(["audit-registry", "--registry", str(tmp_path)])

    assert exc.value.code == 0
    assert calls == []
    assert path.read_text() == before
