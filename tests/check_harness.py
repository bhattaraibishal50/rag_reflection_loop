"""Check the agent instruction files and relative documentation links. Standard library only.

Run:  python tests/check_harness.py      (or: make harness)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPORTERS = ("CLAUDE.md", "GEMINI.md")
SYMLINKS = {".claude/skills": ".agents/skills"}
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def _symlink_errors() -> list[str]:
    errors = []
    for link, target in SYMLINKS.items():
        path = ROOT / link
        if not path.is_symlink():
            errors.append(f"{link} should be a symlink to {target}")
        elif not path.exists() or path.resolve() != (ROOT / target).resolve():
            errors.append(f"{link} does not resolve to {target}")
    return errors


def _import_errors() -> list[str]:
    errors = []
    for name in IMPORTERS:
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            errors.append(f"{name} should be a regular file that imports @AGENTS.md")
        elif "@AGENTS.md" not in path.read_text(encoding="utf-8").splitlines():
            errors.append(f"{name} is missing the line @AGENTS.md")
    return errors


def _link_errors() -> list[str]:
    files = [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"),
             *(ROOT / ".agents").rglob("*.md")]
    errors = []
    for file in files:
        if file.is_symlink():
            continue
        for target in LINK.findall(file.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:|#", target):
                continue  # external URL or in-page anchor
            if not (file.parent / target.split("#")[0]).exists():
                errors.append(f"{file.relative_to(ROOT)}: broken link {target}")
    return errors


def main() -> int:
    errors = _symlink_errors() + _import_errors() + _link_errors()
    for error in errors:
        print(f"  [FAIL] {error}")
    if not errors:
        print("  [ok] agent instruction files and documentation links")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
