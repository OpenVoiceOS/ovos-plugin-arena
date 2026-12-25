"""Compare README.md, AGENTS.md and docs/ with the source of the repository.

Reads files as text and JSON only. It imports nothing from the package.
Run from anywhere: ``python3 docs/check_examples.py``. Exit code 1 on a
difference.
"""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").rglob("*.md"))]
CODE_DIRS = ("arena", "registry", "runner", "benchmarks", "scripts")

# Flags of tools outside this repository: uv, git, pytest, npx.
EXTERNAL_FLAGS = {"--prerelease", "--oneline", "--with-deps"}
TOP_DIRS = (*CODE_DIRS, "docs", "tests", "frontend-static", ".github")
# Constants that a dependency or the CI environment defines.
EXTERNAL_NAMES = {"DEFAULT_CPU_MODEL", "GH_TOKEN"}


def source_files():
    for name in CODE_DIRS:
        yield from (ROOT / name).rglob("*.py")
    for pattern in ("*.mjs", "*.js", "*.astro"):
        for sub in ("src", "scripts"):
            yield from (ROOT / "frontend-static" / sub).rglob(pattern)
        yield from (ROOT / "frontend-static").glob(pattern)


def stems(kind):
    return {p.stem for p in (ROOT / "registry" / kind).rglob("*.json")}


def main():
    sources = {p: p.read_text(encoding="utf-8") for p in source_files()}
    all_source = "\n".join(sources.values())
    flags = set(re.findall(r"""["'](--[a-z][a-z0-9-]*)["']""", all_source))
    subcommands = set(re.findall(r"""add_parser\(\s*["']([a-z-]+)["']""",
                                 sources[ROOT / "arena" / "cli.py"]))
    constants = {}
    for path, text in sources.items():
        if path.suffix != ".py":
            continue
        for node in ast.parse(text).body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id.isupper():
                        constants.setdefault(target.id, []).append(node.value)
    fighters, datasets = stems("competitors"), stems("datasets")
    file_names = {p.name for d in TOP_DIRS for p in (ROOT / d).rglob("*")
                  if "node_modules" not in p.parts}

    errors = []
    counts = dict.fromkeys(
        ("flags", "paths", "subcommands", "constants", "values", "ids", "reasons"), 0)

    def check(kind, ok, page, what):
        counts[kind] += 1
        if not ok:
            errors.append(f"{page.relative_to(ROOT)}: {kind}: {what}")

    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for flag in re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", text):
            check("flags", flag in flags or flag in EXTERNAL_FLAGS, page, flag)
        for token in re.findall(r"`([^`\n]+)`", text):
            if re.fullmatch(r"[\w./-]+\.(py|yml|json|js|mjs|md|yaml)", token):
                top = token.split("/")[0]
                if top in TOP_DIRS:
                    exists = (ROOT / token).exists() or (ROOT / "frontend-static" / token).exists()
                    check("paths", exists, page, token)
                elif "/" not in token and token.endswith((".py", ".yml")):
                    check("paths", token in file_names or (ROOT / token).exists(),
                          page, token)
            match = re.fullmatch(r"([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)(?: = (.+))?", token)
            if not match or match[1] in EXTERNAL_NAMES:
                continue
            name, value = match.groups()
            check("constants", re.search(rf"\b{name}\b", all_source), page, name)
            if value is None or name not in constants:
                continue
            try:
                stated = ast.literal_eval(value)
                actual = [ast.literal_eval(node) for node in constants[name]]
            except (ValueError, SyntaxError):
                continue
            check("values", stated in actual, page, f"{token}, the code has {actual}")
        for sub in re.findall(r"(?:arena\.cli|ovos-arena) ([a-z][a-z-]+)", text):
            check("subcommands", sub in subcommands, page, sub)
        for flag, value in re.findall(r"(--competitors|--dataset) ([a-z][\w.,-]*)", text):
            # --dataset of publish_sample_set is a glob; a <placeholder> does not match
            known = fighters if flag == "--competitors" else datasets
            for name in value.rstrip(".,").split(","):
                # "a,b" in a flag table and "ww-negatives-<lang>" are placeholders
                if len(name) == 1 or name.endswith("-"):
                    continue
                check("ids", name in known, page, f"{flag} {name}")

    reason_sources = sources[ROOT / "arena" / "cli.py"] + sources[ROOT / "arena" / "fraud.py"]
    discards = set(re.findall(
        r"""(?:reason=|"discarded_reason"\] = |VoteDecision\([^()]*, )["']([a-z_]+)["']""",
        reason_sources))
    operations = (ROOT / "docs" / "operations.md").read_text(encoding="utf-8")
    for reason in sorted(discards):
        check("reasons", f"`{reason}`" in operations, ROOT / "docs" / "operations.md",
              f"discard reason {reason} is not listed")
    unranked = set(re.findall(
        r"""unranked_reason = \(?\s*f?["']([a-z_]+(?: [a-z]+)*)""",
        sources[ROOT / "arena" / "metrics.py"]))
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    for reason in sorted(unranked):
        reason = reason.strip()
        check("reasons", f"`{reason}" in index, ROOT / "docs" / "index.md",
              f"unranked reason {reason!r} is not listed")

    print(f"pages: {len(PAGES)}; compared: "
          + ", ".join(f"{n} {kind}" for kind, n in counts.items()))
    for error in errors:
        print(error)
    print(f"differences: {len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
