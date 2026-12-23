"""GitHub Pages publishes only redirects to the Vercel site (issue #1042).

Links to the Pages address are already out there, and the released package's
PyPI page names it until the next release, so each page the build writes
keeps an address there that sends the reader on to the same page.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://stel-docs.vercel.app/"


def _load() -> ModuleType:
    path = ROOT / "scripts" / "docs_redirects.py"
    spec = importlib.util.spec_from_file_location("docs_redirects", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


docs_redirects = _load()


def _site(root: Path) -> Path:
    site = root / "site"
    for page in ["index.html", "404.html", "reference/llm-credentials/index.html", "print.html"]:
        (site / page).parent.mkdir(parents=True, exist_ok=True)
        (site / page).write_text("<html>the real page</html>", encoding="utf-8")
    (site / "assets").mkdir()
    (site / "assets" / "main.css").write_text("body{}", encoding="utf-8")
    return site


def _script_target(stub: str) -> str:
    match = re.search(r"location\.replace\((\"[^\"]*\") \+ location\.hash\)", stub)
    assert match is not None
    return json.loads(match.group(1))


def test_the_site_is_canonical_on_vercel() -> None:
    """The redirects read `site_url`, so it is the one place the host is named."""
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    assert config["site_url"] == BASE


def test_every_page_redirects_to_the_same_page_keeping_its_anchor(tmp_path: Path) -> None:
    out = tmp_path / "pages"
    pages = docs_redirects.write_redirects(_site(tmp_path), out, BASE, "/constellations/")
    assert pages == ["index.html", "print.html", "reference/llm-credentials/index.html"]
    expected = {
        "index.html": BASE,
        "print.html": f"{BASE}print.html",
        "reference/llm-credentials/index.html": f"{BASE}reference/llm-credentials/",
    }
    for page, target in expected.items():
        stub = (out / page).read_text(encoding="utf-8")
        assert _script_target(stub) == target
        assert f'<link rel="canonical" href="{target}">' in stub
        assert f'content="0; url={target}"' in stub
        assert '<meta name="robots" content="noindex">' in stub
    # Assets are not pages: nothing on Pages loads them any more.
    assert not (out / "assets").exists()


def test_a_path_the_build_never_wrote_maps_onto_vercel(tmp_path: Path) -> None:
    """Pages serves 404.html for any unknown path, so its script must strip the
    old prefix and keep the rest: a link to a page renamed since still lands
    on Vercel's own 404, at the right address, rather than on the home page."""
    out = tmp_path / "pages"
    docs_redirects.write_redirects(_site(tmp_path), out, BASE, "/constellations/")
    page = (out / "404.html").read_text(encoding="utf-8")
    assert "the real page" not in page
    assert f"var base = {json.dumps(BASE)}, prefix = {json.dumps('/constellations/')}" in page
    assert "path.slice(prefix.length)" in page
    assert "location.replace(base + path + location.search + location.hash)" in page


@pytest.mark.parametrize(
    ("base", "prefix", "problem"),
    [
        ("http://stel-docs.vercel.app/", "/constellations/", "site_url must be https://"),
        ("https://stel-docs.vercel.app", "/constellations/", "site_url must be https://"),
        (BASE, "constellations", "--prefix must start and end with /"),
    ],
)
def test_a_bad_address_is_refused_before_anything_is_written(
    tmp_path: Path, base: str, prefix: str, problem: str
) -> None:
    out = tmp_path / "pages"
    with pytest.raises(ValueError, match=problem):
        docs_redirects.write_redirects(_site(tmp_path), out, base, prefix)
    assert not out.exists()


def test_the_script_only_ever_clears_a_folder_it_made(tmp_path: Path) -> None:
    site = _site(tmp_path)
    out = tmp_path / "pages"
    docs_redirects.write_redirects(site, out, BASE, "/constellations/")
    (out / "stale.html").write_text("left from a page since removed", encoding="utf-8")
    docs_redirects.write_redirects(site, out, BASE, "/constellations/")
    assert not (out / "stale.html").exists()
    with pytest.raises(ValueError, match="was not made by this script"):
        docs_redirects.write_redirects(site, site, BASE, "/constellations/")
    assert (site / "assets" / "main.css").is_file()


def test_the_workflow_publishes_the_redirects_not_the_site() -> None:
    workflow = (ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    build_at = workflow.index("zensical build --strict")
    redirects_at = workflow.index("python scripts/docs_redirects.py site pages")
    assert build_at < redirects_at
    upload = workflow[workflow.index("upload-pages-artifact") :]
    assert re.search(r"path: pages\n", upload) is not None
    assert "/pages/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
