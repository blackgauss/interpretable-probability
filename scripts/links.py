"""Check relative Markdown destinations and heading fragments, including images."""
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
errors = []
for page in root.rglob("*.md"):
    if set(page.relative_to(root).parts) & {"target", ".git", "build", ".venv", "node_modules"}:
        continue
    text = re.sub(r"(?ms)^```.*?^```", "", page.read_text())
    for href in re.findall(r"\]\(([^)\s]+)\)", text):
        url = urlsplit(href)
        if url.scheme or url.netloc:
            continue
        dest = (page.parent / unquote(url.path)).resolve() if url.path else page
        if not dest.is_relative_to(root) or not dest.exists():
            errors.append((page, href))
        elif url.fragment and dest.suffix == ".md":
            headings = re.findall(r"^#+ (.*)$", dest.read_text(), re.M)
            ids = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
            if unquote(url.fragment) not in ids:
                errors.append((page, href))
for page, href in errors:
    print(page.relative_to(root), href)
raise SystemExit(bool(errors))
