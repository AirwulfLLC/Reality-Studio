"""Links between the documents stay valid."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_local_links_resolve() -> None:
    missing = []
    for md in [*sorted(ROOT.glob("*.md")), *sorted((ROOT / "docs").glob("*.md"))]:
        text = md.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:href|src)="([^"]+)"', text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel = target.split("#")[0].split(":")[0]
            if rel and not (md.parent / rel).resolve().exists():
                missing.append((md.relative_to(ROOT).as_posix(), target))
    assert missing == []
