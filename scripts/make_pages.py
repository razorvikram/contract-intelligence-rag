"""Copy static/index.html to docs/index.html (GitHub Pages) with the Azure API URL filled in.

    python scripts/make_pages.py [API_BASE]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = sys.argv[1] if len(sys.argv) > 1 else \
    "https://contract-intelligence.happymushroom-9aaba141.centralindia.azurecontainerapps.io"

html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
marker = '<meta name="api-base" content="">'
assert marker in html, "api-base meta tag not found"
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(html.replace(marker, f'<meta name="api-base" content="{API}">'),
                                          encoding="utf-8", newline="\n")
print("wrote docs/index.html ->", API)
