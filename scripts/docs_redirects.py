"""Turn a built docs site into redirects to the host that now serves it (issue #1042).

GitHub Pages served the site until Vercel took over (ADR-0080, #1031). Links
to the Pages address are already out there, and the released package's PyPI
page names it until the next release, so Pages keeps publishing, but only
redirects: for every page the build wrote, a stub at the same path that sends
the reader to the same path at `site_url`, keeping the `#anchor`, and a 404
page that does the same for any path the build never wrote. The workflow runs
it after the build:

    python scripts/docs_redirects.py site pages --prefix /constellations/
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

import yaml

# Written into the output folder, so a rerun only ever deletes a folder it made.
MARKER = ".redirects-by-docs-redirects"

_STUB = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>The stel docs have moved</title>
<link rel="canonical" href="{href}">
<meta name="robots" content="noindex">
<meta http-equiv="refresh" content="0; url={href}">
<script>location.replace({js} + location.hash)</script>
</head>
<body>
<p>The stel docs have moved to <a href="{href}">{text}</a>.</p>
</body>
</html>
"""

# For a path the build never wrote. Pages serves this with a 404 status, so
# only the script can carry the reader on; without it they land on the home page.
_NOT_FOUND = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>The stel docs have moved</title>
<meta name="robots" content="noindex">
<script>
var base = {base}, prefix = {prefix}, path = location.pathname;
if (path.indexOf(prefix) === 0) path = path.slice(prefix.length);
location.replace(base + path + location.search + location.hash);
</script>
<meta http-equiv="refresh" content="0; url={href}">
</head>
<body>
<p>The stel docs have moved to <a href="{href}">{text}</a>.</p>
</body>
</html>
"""


def target_of(page: str, base: str) -> str:
    """The address on the new host of a page the build wrote at `page`."""
    if page == "index.html":
        return base
    if page.endswith("/index.html"):
        return base + page.removesuffix("index.html")
    return base + page


def stub(target: str) -> str:
    return _STUB.format(href=html.escape(target), js=json.dumps(target), text=html.escape(target))


def not_found(base: str, prefix: str) -> str:
    return _NOT_FOUND.format(
        base=json.dumps(base),
        prefix=json.dumps(prefix),
        href=html.escape(base),
        text=html.escape(base),
    )


def write_redirects(site: Path, out: Path, base: str, prefix: str) -> list[str]:
    """Write a stub into `out` for every page under `site`, and the 404 page."""
    if not base.startswith("https://") or not base.endswith("/"):
        raise ValueError(f"docs_redirects: site_url must be https:// and end in /, not {base!r}")
    if not prefix.startswith("/") or not prefix.endswith("/"):
        raise ValueError(f"docs_redirects: --prefix must start and end with /, not {prefix!r}")
    if out.exists():
        if not (out / MARKER).is_file():
            raise ValueError(f"docs_redirects: {out} exists and was not made by this script")
        shutil.rmtree(out)
    pages = sorted(
        path.relative_to(site).as_posix()
        for path in site.rglob("*.html")
        if path.relative_to(site).as_posix() != "404.html"
    )
    if "index.html" not in pages:
        raise ValueError(f"docs_redirects: {site} has no index.html; build the site first")
    for page in pages:
        written = out / page
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_text(stub(target_of(page, base)), encoding="utf-8")
    (out / "404.html").write_text(not_found(base, prefix), encoding="utf-8")
    (out / MARKER).write_text("", encoding="utf-8")
    return pages


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("site", type=Path, help="the built site")
    parser.add_argument("out", type=Path, help="where to write the redirects")
    parser.add_argument("--config", type=Path, default=Path("mkdocs.yml"))
    parser.add_argument("--prefix", required=True, help="the path the old host serves from")
    args = parser.parse_args(argv)
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["site_url"]
    pages = write_redirects(args.site, args.out, base, args.prefix)
    print(f"docs_redirects: {len(pages)} pages in {args.out}/ redirect to {base}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
