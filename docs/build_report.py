"""Build docs/report/thesis.pdf from docs/report/thesis.md.

Needs Google Chrome or Chromium (set CHROME to its path if it is not found), and internet
access for the Mermaid library that draws the figures.

Run:  python docs/build_report.py      (or: make report)
"""
from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt
from pypdf import PdfReader

REPORT = Path(__file__).resolve().parent / "report"
SOURCE, OUTPUT = REPORT / "thesis.md", REPORT / "thesis.pdf"
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js"
CHROMES = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
           "google-chrome", "chromium", "chromium-browser", "chrome")

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>
@page {{ size: A4; margin: 25mm 22mm; @bottom-center {{ content: counter(page); font: 10pt serif; }} }}
body {{ font: 11.5pt/1.5 "Times New Roman", serif; color: #000; }}
h1, h2, h3 {{ line-height: 1.25; break-after: avoid; }}
h1 {{ font-size: 20pt; break-before: page; }} h1:first-of-type {{ break-before: auto; }}
h2 {{ font-size: 15pt; }} h3 {{ font-size: 12.5pt; }}
hr {{ display: none; }}
table {{ border-collapse: collapse; width: 100%; font-size: 10pt; }}
th, td {{ border: 1px solid #888; padding: 4px 6px; text-align: left; vertical-align: top; }}
tr, .mermaid {{ break-inside: avoid; }}
blockquote {{ margin: 1em 0; padding: 0 1em; border-left: 3px solid #999; }}
code {{ font-size: 9.5pt; overflow-wrap: anywhere; }} a {{ color: inherit; overflow-wrap: anywhere; }}
p:has(+ .mermaid) {{ break-after: avoid; }}  /* keep captions with figures */
.mermaid {{ text-align: center; margin: 1em 0; }}
.mermaid svg {{ max-width: 100%; max-height: 150mm; }}
</style></head><body>{body}
<script src="{mermaid}"></script>
<script>mermaid.initialize({{ startOnLoad: true, theme: "neutral" }});</script>
</body></html>"""


def _find_chrome() -> str:
    for candidate in (os.getenv("CHROME"), *CHROMES):
        if candidate and (found := shutil.which(candidate)):
            return found
    raise SystemExit("Chrome or Chromium not found. Set CHROME to its full path.")


def _to_html(markdown: str) -> str:
    md = MarkdownIt("commonmark", {"html": True, "breaks": True}).enable(["table", "strikethrough"])
    default_fence = md.renderer.rules["fence"]

    def fence(tokens, idx, options, env):
        if tokens[idx].info.strip() == "mermaid":
            return f'<div class="mermaid">{html.escape(tokens[idx].content)}</div>'
        return default_fence(tokens, idx, options, env)

    md.renderer.rules["fence"] = fence
    title = re.search(r"^# (.+)$", markdown, re.M).group(1)
    return PAGE.format(title=html.escape(title), body=md.render(markdown), mermaid=MERMAID)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        page, pdf = Path(tmp) / "thesis.html", Path(tmp) / "thesis.pdf"
        page.write_text(_to_html(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
        subprocess.run(
            [_find_chrome(), "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}/profile",
             "--no-first-run", "--no-pdf-header-footer", "--virtual-time-budget=20000",
             f"--print-to-pdf={pdf}", page.as_uri()],
            check=True, capture_output=True, timeout=120)
        pages = PdfReader(pdf).pages
        text = "\n".join(p.extract_text() for p in pages)
        # Undrawn figures show up as their Mermaid source text.
        if "flowchart" in text or "Syntax error" in text:
            print("[FAIL] Figures were not drawn (is there internet access?). PDF not updated.")
            return 1
        shutil.copyfile(pdf, OUTPUT)
    print(f"Wrote {OUTPUT} ({len(pages)} pages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
