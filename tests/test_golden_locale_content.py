"""Regression tests for locale-content warnings in the golden build."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
MODULE_PATH = ROOT / "scripts" / "build_golden_utterances.py"

_spec = importlib.util.spec_from_file_location("build_golden_utterances", MODULE_PATH)
build_golden_utterances = importlib.util.module_from_spec(_spec)
sys.modules["build_golden_utterances"] = build_golden_utterances
_spec.loader.exec_module(build_golden_utterances)

FINNISH_UTTERANCES = [
    "uusi hälytykset",
    "uusi herätä minut",
    "luo hälytykset",
    "minulla on ajastimet",
    "aikataulu ajastimet",
    "luo ajastimet",
    "aikataulu muistutukset",
    "luo muistutukset",
    "uusi muistutukset",
    "Hävitä hälytykset",
    "selkeä hälytykset",
    "Hävitä hälytys",
    "me hälytys",
    "me herätä minut",
    "lue hälytys",
]

SWEDISH_UTTERANCES = [
    "sätt ett alarm på klockan sex i morgon",
    "väck mig klockan halv sju",
    "sätt en timer på femton minuter",
    "Hurdant väder blir det de närmaste två dagarna?",
    "Kan du berätta hur många grader termometern visar just nu?",
]


def _jsonl(utterances):
    return "\n".join(
        json.dumps(
            {
                "skill_id": "ovos-skill-alerts.openvoiceos",
                "utterance": utterance,
                "intent_label": "create_alarm",
            },
            ensure_ascii=False,
        )
        for utterance in utterances
    )


def _run_build(monkeypatch, tmp_path, files):
    monkeypatch.setattr(build_golden_utterances, "_gh_session", lambda: object())
    monkeypatch.setattr(
        build_golden_utterances,
        "list_org_repos",
        lambda org, repo_filter, session: ["ovos-skill-alerts"],
    )
    monkeypatch.setattr(
        build_golden_utterances,
        "fetch_golden_files",
        lambda org, repos, session: (files, []),
    )
    return build_golden_utterances.main(["--out", str(tmp_path / "out")])


def test_build_reports_finnish_rows_under_swedish_locale(tmp_path, monkeypatch, capsys):
    files = [
        (
            "ovos-skill-alerts",
            "test/end2end/golden_utterances_sv-FI.jsonl",
            _jsonl(FINNISH_UTTERANCES),
        )
    ]

    result = _run_build(monkeypatch, tmp_path, files)
    captured = capsys.readouterr()

    assert result == 0
    assert "LOCALE CONTENT WARNINGS (15)" in captured.err
    assert "sv-FI[0]" in captured.err
    assert "sv-FI[14]" in captured.err
    assert "uusi hälytykset" in captured.err
    assert "lue hälytys" in captured.err


def test_build_does_not_report_matching_locale_content(tmp_path, monkeypatch, capsys):
    files = [
        (
            "ovos-skill-alerts",
            "test/end2end/golden_utterances_sv-FI.jsonl",
            _jsonl(SWEDISH_UTTERANCES),
        ),
        (
            "ovos-skill-alerts",
            "test/end2end/golden_utterances_fi-FI.jsonl",
            _jsonl(FINNISH_UTTERANCES),
        ),
        (
            "ovos-skill-alerts",
            "test/end2end/golden_utterances_en-US.jsonl",
            _jsonl(["set an alarm for six tomorrow"]),
        ),
    ]

    result = _run_build(monkeypatch, tmp_path, files)
    captured = capsys.readouterr()

    assert result == 0
    assert "LOCALE CONTENT WARNINGS" not in captured.err


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="OpenVoiceOS/ovos-plugin-arena#259")
def test_build_skips_non_string_utterance(tmp_path, monkeypatch):
    files = [
        (
            "ovos-skill-alerts",
            "test/end2end/golden_utterances_en-US.jsonl",
            _jsonl([123, "set an alarm", "cancel the alarm"]),
        )
    ]

    result = _run_build(monkeypatch, tmp_path, files)

    assert result == 0
    output = tmp_path / "out" / "en-US" / "test.jsonl"
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["utterance"] for row in rows] == ["set an alarm", "cancel the alarm"]
