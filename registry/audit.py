"""Read-only audit of pinned Hugging Face revisions."""
from __future__ import annotations

import re
from pathlib import Path

from registry.loaders import load_all_competitors, load_all_datasets
from registry.schemas import HuggingFaceSource

_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _pinned_entries(registry_root: Path) -> list[tuple[str, str, str, str]]:
    """Return ``(entry_id, repo_type, repo_id, revision)`` for immutable pins."""
    entries: list[tuple[str, str, str, str]] = []
    for dataset in load_all_datasets(registry_root):
        source = dataset.source
        if isinstance(source, HuggingFaceSource) and _SHA40_RE.match(source.revision or ""):
            entries.append((dataset.dataset_id, "dataset", source.hf_id, source.revision))
    for competitor in load_all_competitors(registry_root):
        revision = competitor.model_revision or ""
        if competitor.model_hf_repo and _SHA40_RE.match(revision):
            entries.append(
                (competitor.competitor_id, "model", competitor.model_hf_repo, revision)
            )
    return entries


def audit_registry(registry_root: Path) -> tuple[list[str], list[str]]:
    """Report remote refs that differ from immutable pins, without writing files.

    Returns ``(report_lines, errors)``. Remote refs are read directly from the
    Hub; no local cache is used. Branch and tag pins are not immutable and are
    therefore left alone.
    """
    import huggingface_hub

    api = huggingface_hub.HfApi()
    refs_cache: dict[tuple[str, str], object] = {}
    report: list[str] = []
    errors: list[str] = []

    for entry_id, repo_type, repo_id, pinned in _pinned_entries(registry_root):
        key = (repo_type, repo_id)
        if key not in refs_cache:
            try:
                refs_cache[key] = api.list_repo_refs(repo_id, repo_type=repo_type)
            except Exception as exc:
                refs_cache[key] = exc
        refs = refs_cache[key]
        if isinstance(refs, Exception):
            errors.append(f"{entry_id}: cannot read {repo_type} refs for {repo_id}: {refs}")
            continue

        for tag in getattr(refs, "tags", None) or []:
            if tag.target_commit != pinned:
                report.append(
                    f"{entry_id}: newer remote tag {tag.name} -> {tag.target_commit} "
                    f"(pinned {pinned})"
                )
        for branch in getattr(refs, "branches", None) or []:
            if branch.target_commit != pinned:
                report.append(
                    f"{entry_id}: remote head {branch.name} -> {branch.target_commit} "
                    f"(pinned {pinned})"
                )

    return report, errors
