#!/usr/bin/env python3
"""Convert comtradebench_paper.md → HTML → PDF (via Chrome headless).

Run: /usr/bin/python3 paper/build_pdf.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
MD_PATH = HERE / "comtradebench_paper.md"
HTML_PATH = HERE / "comtradebench_paper.html"
PDF_PATH = HERE / "comtradebench_paper.pdf"
PROJECT_ROOT = HERE.parent  # so ../benchmark_results.png resolves

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Paper-style CSS — Times Roman, 11pt, justified, single-column.
CSS = """
@page { size: A4; margin: 1in; }
body {
  font-family: "Times New Roman", Times, serif;
  font-size: 11pt;
  line-height: 1.45;
  color: #111;
  text-align: justify;
  max-width: 6.5in;
  margin: 0 auto;
}
h1 {
  font-size: 18pt;
  text-align: center;
  margin-top: 0.25in;
  margin-bottom: 0.1in;
}
h1 + p { /* author block */
  text-align: center;
  font-size: 11pt;
  margin-bottom: 0.05in;
}
h1 + p + p + p em { /* venue note */
  display: block;
  text-align: center;
  font-style: italic;
  font-size: 10pt;
  color: #555;
}
h2 {
  font-size: 13pt;
  margin-top: 0.3in;
  margin-bottom: 0.1in;
  border-bottom: 1px solid #ccc;
  padding-bottom: 4px;
}
h3 {
  font-size: 12pt;
  margin-top: 0.2in;
  margin-bottom: 0.08in;
  font-weight: bold;
}
p { margin: 0 0 0.1in 0; }
strong { font-weight: bold; }
em { font-style: italic; }
code, pre {
  font-family: "Courier New", monospace;
  font-size: 9.5pt;
  background-color: #f5f5f5;
  border-radius: 2px;
}
code { padding: 0 4px; }
pre {
  padding: 8px 10px;
  border: 1px solid #ddd;
  page-break-inside: avoid;
  white-space: pre-wrap;
  word-wrap: break-word;
}
table {
  border-collapse: collapse;
  margin: 0.1in auto;
  font-size: 10pt;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid #999;
  padding: 4px 8px;
  text-align: left;
  vertical-align: top;
}
th { background-color: #eee; font-weight: bold; }
td.num, th[align="right"], td[align="right"] { text-align: right; }
img {
  max-width: 100%;
  display: block;
  margin: 0.15in auto;
  border: 1px solid #ddd;
}
hr {
  border: 0;
  border-top: 1px solid #ddd;
  margin: 0.2in 0;
}
ul, ol { margin: 0.05in 0 0.1in 0.3in; padding: 0; }
li { margin-bottom: 0.04in; }
blockquote {
  border-left: 3px solid #999;
  margin: 0.1in 0;
  padding: 0.05in 0.15in;
  color: #444;
  font-style: italic;
}
.figure { text-align: center; font-size: 10pt; color: #555; font-style: italic; }
"""


def main() -> None:
    if not MD_PATH.exists():
        sys.exit(f"missing: {MD_PATH}")
    if not shutil.which(CHROME) and not Path(CHROME).exists():
        sys.exit(f"Chrome not found at {CHROME}")

    md_text = MD_PATH.read_text(encoding="utf-8")

    # Convert relative image paths from ../FILE.png  → absolute file:// URLs
    md_text = md_text.replace(
        "../benchmark_results.png",
        f"file://{PROJECT_ROOT}/benchmark_results.png",
    )
    md_text = md_text.replace(
        "../grpo_envelope.png",
        f"file://{PROJECT_ROOT}/grpo_envelope.png",
    )

    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "footnotes"],
    )

    full_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>ComtradeBench: An OpenEnv Benchmark for Reliable LLM Tool-Use Under Adversarial API Conditions</title>
  <style>{CSS}</style>
</head>
<body>
{html_body}
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"wrote: {HTML_PATH} ({len(full_html):,} chars)")

    # Chrome headless → PDF
    cmd = [
        CHROME,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        f"file://{HTML_PATH}",
    ]
    print("running:", " ".join(cmd[:1] + ["..."] + cmd[-2:]))
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        print("Chrome stderr:", res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    print(f"wrote: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
