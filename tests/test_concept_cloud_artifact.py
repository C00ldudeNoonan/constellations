from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from stel.concept_cloud import (
    Concept,
    ConceptCloudExport,
    ConceptEdge,
    DagNode,
    DagPlane,
    Provenance,
    placeholder_export,
    render_concept_cloud,
    write_concept_cloud,
)


def _extract_data_island(html: str) -> dict[str, Any]:
    match = re.search(
        r'<script id="cc-data" type="application/json">(.*?)</script>', html, re.S
    )
    assert match, "artifact must embed a cc-data JSON island"
    return json.loads(match.group(1))


def test_render_embeds_the_bundle_and_replaces_the_sentinel() -> None:
    export = placeholder_export()
    html = render_concept_cloud(export)
    assert "__CONCEPT_CLOUD_DATA__" not in html
    island = _extract_data_island(html)
    assert island["project"] == "invoice_pipeline"
    assert {c["display"] for c in island["concepts"]} == {"Acme Corp", "Globex", "New York"}
    # dag edge alias survives the round trip.
    assert island["dag_plane"]["edges"][0]["from"].startswith("source.")


def test_render_inlines_the_vendored_library_by_default() -> None:
    # A rendered artifact must be self-contained: the 3d-force-graph library is
    # inlined so it renders offline with no network.
    html = render_concept_cloud(placeholder_export())
    assert "3d-force-graph - https://github.com/vasturiano" in html
    assert "/*__CONCEPT_CLOUD_LIB__*/" not in html


def test_render_can_skip_library_inlining() -> None:
    html = render_concept_cloud(placeholder_export(), inline_lib=False)
    assert "3d-force-graph - https://github.com/vasturiano" not in html
    # The CDN fallback loader is still present for an online viewer.
    assert 'createElement("script")' in html


def test_render_does_not_hard_block_on_the_cdn() -> None:
    # The library must be injected dynamically (non-blocking), not via a static
    # <script src> that would hang the page if the CDN is slow/unreachable.
    html = render_concept_cloud(placeholder_export())
    assert '<script src="https://unpkg.com/3d-force-graph"></script>' not in html
    assert 'createElement("script")' in html
    # And it must degrade to a legible message.
    assert "Couldn't load the 3d-force-graph library" in html


def test_render_escapes_angle_brackets_to_prevent_script_breakout() -> None:
    # A concept display carrying HTML must not be able to break out of the
    # <script> island; `<` is escaped to its JSON unicode form.
    export = ConceptCloudExport(
        generated_at="2026-08-04T00:00:00Z",
        project="p",
        dag_plane=DagPlane(
            nodes=(DagNode(id="model.p.m", label="m", resource_type="model"),)
        ),
        concepts=(
            Concept(
                canonical_id="org:x",
                display="</script><script>alert(1)</script>",
                frequency=1,
                provenance=Provenance(model="m"),
            ),
        ),
    )
    html = render_concept_cloud(export)
    assert "</script><script>alert(1)" not in html
    assert "\\u003c/script>" in html
    # The escaped payload is still valid JSON and decodes back to the original.
    island = _extract_data_island(html)
    assert island["concepts"][0]["display"] == "</script><script>alert(1)</script>"


def test_the_title_and_subtitle_default_to_the_hardcoded_header() -> None:
    export = placeholder_export()
    html = render_concept_cloud(export)
    assert html.count("stel star map") == 2  # <title> and the <h1>
    assert "SUBTITLE_OVERRIDE = null" in html
    assert "__CONCEPT_CLOUD_TITLE__" not in html
    assert "__CONCEPT_CLOUD_SUBTITLE__" not in html


def test_an_operator_title_and_subtitle_replace_the_default() -> None:
    export = placeholder_export()
    html = render_concept_cloud(export, title="Risk factors", subtitle="2010-2024")
    assert "stel star map" not in html
    assert "<title>Risk factors</title>" in html
    assert "Risk factors <small" in html
    assert 'SUBTITLE_OVERRIDE = "2010-2024"' in html


def test_the_title_is_escaped_to_prevent_markup_breakout() -> None:
    html = render_concept_cloud(placeholder_export(), title="</title><script>alert(1)</script>")
    assert "<script>alert(1)" not in html
    assert "&lt;/title&gt;&lt;script&gt;" in html


def test_the_subtitles_quote_is_escaped_to_prevent_markup_breakout() -> None:
    html = render_concept_cloud(
        placeholder_export(), subtitle="</script><script>alert(1)</script>"
    )
    assert "<script>alert(1)" not in html
    assert "\\u003c/script>" in html


def test_bundle_text_matching_a_sentinel_does_not_corrupt_the_data_island() -> None:
    # Regression: title/subtitle substitution must run before the bundle is
    # embedded. A project name or concept display can happen to contain a
    # sentinel's literal string; if substitution ran afterward it would rewrite
    # that text inside the JSON island instead of the heading, and a subtitle
    # containing a quote would break `JSON.parse` outright.
    export = ConceptCloudExport(
        generated_at="2026-08-04T00:00:00Z",
        project="x __CONCEPT_CLOUD_SUBTITLE__ y",
        dag_plane=DagPlane(
            nodes=(DagNode(id="model.p.m", label="m", resource_type="model"),)
        ),
        concepts=(
            Concept(
                canonical_id="org:x",
                display="__CONCEPT_CLOUD_TITLE__",
                frequency=1,
                provenance=Provenance(model="m"),
            ),
        ),
    )
    html = render_concept_cloud(export, subtitle='say "hi"')
    island = _extract_data_island(html)
    assert island["project"] == "x __CONCEPT_CLOUD_SUBTITLE__ y"
    assert island["concepts"][0]["display"] == "__CONCEPT_CLOUD_TITLE__"
    assert 'SUBTITLE_OVERRIDE = "say \\"hi\\""' in html


def test_write_concept_cloud_creates_the_file(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "cloud.html"
    written = write_concept_cloud(placeholder_export(), out)
    assert written == out
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_cli_concept_cloud_placeholder_writes_artifact(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from stel.cli import cli

    out = tmp_path / "cloud.html"
    result = CliRunner().invoke(
        cli, ["concept-cloud", "--placeholder", "--output", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "invoice_pipeline" in _extract_data_island(out.read_text(encoding="utf-8"))["project"]


def test_cli_concept_cloud_threads_title_and_subtitle(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from stel.cli import cli

    out = tmp_path / "cloud.html"
    result = CliRunner().invoke(
        cli,
        [
            "concept-cloud",
            "--placeholder",
            "--output",
            str(out),
            "--title",
            "Risk factors",
            "--subtitle",
            "2010-2024",
        ],
    )
    assert result.exit_code == 0, result.output
    html = out.read_text(encoding="utf-8")
    assert "<title>Risk factors</title>" in html
    assert 'SUBTITLE_OVERRIDE = "2010-2024"' in html


def test_cli_concept_cloud_takes_the_documented_short_output_flag(tmp_path: Path) -> None:
    """Every example in docs/reference.md writes `-o cloud.html`; the option
    had only its long form, so the first command a reader copied failed."""
    from click.testing import CliRunner

    from stel.cli import cli

    out = tmp_path / "cloud.html"
    result = CliRunner().invoke(cli, ["concept-cloud", "--placeholder", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_cli_concept_cloud_requires_a_source() -> None:
    from click.testing import CliRunner

    from stel.cli import cli

    result = CliRunner().invoke(cli, ["concept-cloud"])
    assert result.exit_code != 0
    assert "--linking-model" in result.output


def test_demo_export_is_valid_and_sizable() -> None:
    from stel.concept_cloud import demo_export, parse_concept_cloud_export

    export = demo_export()
    assert len(export.concepts) >= 40
    assert len(export.concept_edges) >= 30
    assert any(e.directed for e in export.concept_edges)  # has asserted relations
    assert len({c.label for c in export.concepts}) >= 6  # varied types for color
    # Round-trips through the parse gate (referential validation, versioning).
    parse_concept_cloud_export(json.loads(export.to_json()))


def test_render_pins_canvas_to_viewport() -> None:
    # Regression: the WebGL canvas initialized 0x0 when the container had not
    # laid out; the artifact must size the graph to the viewport explicitly.
    html = render_concept_cloud(placeholder_export())
    assert ".width(window.innerWidth)" in html
    assert 'addEventListener("resize"' in html


def test_cli_concept_cloud_demo_writes_sizable_artifact(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from stel.cli import cli

    out = tmp_path / "demo.html"
    result = CliRunner().invoke(cli, ["concept-cloud", "--demo", "--output", str(out)])
    assert result.exit_code == 0, result.output
    island = _extract_data_island(out.read_text(encoding="utf-8"))
    assert island["project"] == "economic_data"
    assert len(island["concepts"]) >= 40


def test_render_includes_orphan_and_filter_controls() -> None:
    html = render_concept_cloud(placeholder_export())
    # Orphan highlight + filtering controls are present and wired.
    assert 'id="orphans"' in html and "highlightOrphans" in html
    assert "isOrphan" in html          # orphan = no meaningful edges
    assert 'id="minfreq"' in html and "minFreq" in html
    # The plane checkbox became the lineage-mode toggle in v2 (#345), and it
    # defaults OFF: the star map is the primary view.
    assert 'id="lineage"' in html and "lineageMode" in html
    assert 'id="lineage"> Lineage' in html and "checked" not in html.split(
        'id="lineage"'
    )[0].rsplit("<label", 1)[-1]


def test_render_includes_the_dimension_picker_and_entry_point() -> None:
    """v2 (#345): the color-by picker, dimension-aware legend, and the entry
    point that opens on the hottest concept instead of the whole hairball."""
    from stel.concept_cloud import demo_export

    html = render_concept_cloud(demo_export())
    assert 'id="colorby"' in html and "buildColorBy" in html
    assert "HEAT_COLORS" in html          # retrieval reads as temperature
    assert "entryNode" in html            # opens on something specific
    assert '"retrieval"' in html          # demo dimension serialized
    assert "stel star map" in html


def test_the_viewer_reads_the_lens_contract() -> None:
    """v7 (#345): an ordinal lens colors along the ramp, an unavailable lens is
    listed with its reason rather than drawn, and the caption counts what the
    export left out. Exercised in a browser against the demo; pinned here so a
    template edit that drops one of the reads fails."""
    from stel.concept_cloud import demo_export
    from stel.concept_cloud.schema import Coverage

    export = demo_export().model_copy(
        update={"coverage": Coverage(concepts_total=4318, unmatched_mentions=12)}
    )
    html = render_concept_cloud(export)
    data = _extract_data_island(html)

    assert data["coverage"] == {"concepts_total": 4318, "unmatched_mentions": 12}
    assert any(d["ordinal"] for d in data["dimensions"])
    assert "dim.ordinal ? rampColor(i, dim.values.length)" in html
    assert "DATA.unavailable_dimensions" in html
    assert 'cov.concepts_total.toLocaleString() + " concepts"' in html


def test_a_legend_value_is_text_not_markup() -> None:
    """A `--dimension` value is warehouse text. Interpolated into the legend's
    innerHTML, a value like `<img onerror=...>` ran in every copy of a shared
    artifact; it is appended as a text node instead."""
    html = render_concept_cloud(placeholder_export())

    assert "row.append(v);" in html
    assert "></span>${v}`" not in html


def test_baked_positions_pin_concept_nodes() -> None:
    """Concepts with positions are pinned (fx/fy/fz): position IS the meaning,
    and the force simulation would erase the projection in seconds. This is a
    recorded deviation from 'seed then relax'."""
    from stel.concept_cloud import demo_export

    html = render_concept_cloud(demo_export())
    assert "node.fx = c.position.x" in html
    assert "node.fy = c.position.y * SPACING + Y_OFFSET" in html


def test_render_carries_the_star_motif() -> None:
    """The constellation look (#345 follow-up): glowing star sprites tinted by
    the active dimension, a drifting faded starfield, depth fog, and sky-chart
    labels on the brightest concepts. All of it degrades to the library's
    default rendering when THREE is unavailable."""
    from stel.concept_cloud import demo_export

    html = render_concept_cloud(demo_export())
    assert "makeGlowTexture" in html and "SpriteMaterial" in html
    assert "addStarfield" in html and "drift" in html    # slightly moving stars
    assert "FogExp2" in html                              # depth cue
    assert "makeLabelSprite" in html                      # sky-chart labels
    assert 'backgroundColor("rgba(0,0,0,0)")' in html     # nebula CSS shows through
    assert "window.THREE" in html and "return undefined" in html  # graceful fallback
    # A star is a crisp sphere core with the halo behind it: a lone sprite
    # pixelates as its texture scales and reads flat.
    assert "SphereGeometry" in html and "MeshBasicMaterial" in html
    assert "__coreMaterial" in html


def test_lineage_mode_shows_beams_without_requiring_a_selection() -> None:
    """The point of lineage mode is seeing the two maps connected. Beams used
    to draw only for a selected star, so toggling the mode showed nothing
    until a blind click; now every beam shows faintly and the selected star's
    brighten."""
    from stel.concept_cloud import demo_export

    html = render_concept_cloud(demo_export())
    assert "? touching.has(linkKey(l)) : true" in html
    # Two-state beam color: bright when traced, ember otherwise.
    assert "#ffcb47" in html and "#7a6329" in html


# ── display names and descriptions (#554) ──────────────────────────────────


def _described_export(description: str) -> ConceptCloudExport:
    return ConceptCloudExport(
        generated_at="2026-08-04T00:00:00Z",
        project="p",
        dag_plane=DagPlane(
            nodes=(DagNode(id="model.p.m", label="m", resource_type="model"),)
        ),
        concepts=(
            Concept(
                canonical_id="org:pnr",
                display="Pentair",
                description=description,
                frequency=1,
                provenance=Provenance(model="m"),
            ),
        ),
    )


def test_a_concept_description_reaches_the_bundle_and_the_viewer() -> None:
    """"I need to know what the entities mean" -- the first thing a user said
    on opening a real map of tickers and acronyms (issue #554)."""
    html = render_concept_cloud(
        _described_export("Water treatment equipment maker (NYSE: PNR).")
    )
    island = _extract_data_island(html)
    assert island["concepts"][0]["description"] == (
        "Water treatment equipment maker (NYSE: PNR)."
    )
    # Both surfaces the issue asks for: the click panel and the hover tooltip.
    assert 'class="desc"' in html
    assert "n.description ?" in html


def test_the_viewer_escapes_warehouse_text_before_it_becomes_markup() -> None:
    """Descriptions are free text an operator wrote, and the panel and the
    library's tooltip both render as HTML. The JSON island is already
    breakout-proof; this is the second half of that."""
    html = render_concept_cloud(_described_export("<img src=x onerror=alert(1)>"))
    # The payload survives into the bundle verbatim (escaped only as JSON)...
    assert _extract_data_island(html)["concepts"][0]["description"] == (
        "<img src=x onerror=alert(1)>"
    )
    # ...and every place it can reach markup goes through `esc`.
    assert "const esc = s =>" in html
    assert "${esc(node.description)}" in html
    assert "${esc(truncate(n.description, 90))}" in html
    assert "${esc(node.name)}" in html
    # No unescaped interpolation of node text is left in the detail panel.
    assert "${node.name}" not in html
    assert "${node.id}" not in html


# ─── v3: the period slider (issue #553) ─────────────────────────────────────


def _timed_export() -> ConceptCloudExport:
    """A bundle with a period axis, as `--time-field` produces."""
    return ConceptCloudExport(
        generated_at="2026-01-01T00:00:00Z",
        project="timed",
        dag_plane=DagPlane(nodes=()),
        concepts=(
            Concept(
                canonical_id="FERC", display="FERC", frequency=3,
                provenance=Provenance(model="link_entities", documents=3),
                by_period={"2019": 1, "2020": 1, "2021": 1},
            ),
            Concept(
                canonical_id="COVID", display="COVID-19", frequency=2,
                provenance=Provenance(model="link_entities", documents=2),
                by_period={"2020": 2},
            ),
        ),
        periods=("2019", "2020", "2021"),
    )


def test_the_period_slider_is_wired_to_the_bundle_axis() -> None:
    """v3 (#553): a period control that steps the axis the bundle carries."""
    html = render_concept_cloud(_timed_export())

    assert 'id="period"' in html and 'id="period-ctl"' in html
    # The axis comes from the bundle, not from the concepts.
    assert "DATA.periods" in html
    # Stop 0 is "all periods", so the totals stay one drag away.
    assert 'id="period-val">all<' in html
    assert "periodFreq" in html and "periodWeight" in html


def test_the_period_control_stays_hidden_without_an_axis() -> None:
    """A bundle with no time field must not grow a slider over nothing."""
    html = render_concept_cloud(placeholder_export())
    island = _extract_data_island(html)

    assert island["periods"] == []
    # Present in the template but not shown: the control reveals itself only
    # when `DATA.periods` is non-empty.
    assert 'id="period-ctl" style="display:none"' in html


def test_the_period_never_feeds_the_force_simulation() -> None:
    """Layout is computed once over every period, so a star that grows is
    recognisably the same star (#553, and #555's first item).

    `nodeVal` drives the simulation, so it must read the *total*. The period
    changes only what a star looks like — its drawn radius — and whether it
    is shown at all.
    """
    html = render_concept_cloud(_timed_export())

    # The simulation reads the unchanging total...
    assert ".nodeVal(n => n.kind === \"dag\" ? 6 : Math.max(2, n.val))" in html
    # ...while appearance and visibility read the period.
    assert "starRadius(periodFreq(n)) / n.__baseRadius" in html
    assert "if (period !== null && freq === 0) return false;" in html


# ─── the concept history and edge strength (issue #555 items 2 and 4) ───────


def _weighted_export() -> ConceptCloudExport:
    """A bundle whose edges carry unequal weights, as a real corpus produces."""
    return ConceptCloudExport(
        generated_at="2026-01-01T00:00:00Z",
        project="weighted",
        dag_plane=DagPlane(nodes=()),
        concepts=(
            Concept(
                canonical_id="FERC", display="FERC", frequency=3,
                provenance=Provenance(model="link_entities", documents=3),
                by_period={"2019": 1, "2020": 1, "2021": 1},
            ),
            Concept(
                canonical_id="COVID", display="COVID-19", frequency=2,
                provenance=Provenance(model="link_entities", documents=2),
                by_period={"2020": 2},
            ),
        ),
        concept_edges=(
            ConceptEdge(
                source="FERC", target="COVID", relation_type="co_occurs",
                weight=900, by_period={"2020": 900},
            ),
        ),
        periods=("2019", "2020", "2021"),
    )


def test_the_detail_card_draws_a_concept_history() -> None:
    """The per-period counts become a strip, not just the current count (#555).

    The bundle has carried `by_period` since #553 and the card read exactly one
    number out of it. "When did this arrive and when did it matter most" is the
    question a risk-factor map is usually asked, and the totals cannot answer
    it.
    """
    html = render_concept_cloud(_timed_export())

    assert "function sparkline(node)" in html
    # Actually reached from the card, rather than defined and orphaned.
    assert "sparkline(node) +" in html
    assert '<div class="spark">' in html
    # The strip is read against the period slider: the current bar is lit.
    assert '`<i class="${p === period ? "now" : ""}" ' in html
    # ...and it says the two dates that make the strip worth reading.
    assert '<span class="k">first</span>' in html
    assert '<span class="k">peak</span>' in html


def test_an_absent_period_draws_no_bar_rather_than_a_stub() -> None:
    """A gap in the strip is a fact about the corpus, not a rendering artifact.

    This is the assertion worth having: giving every slot a minimum height
    makes "named once" and "not named yet" look identical, which is precisely
    the distinction the strip exists to show. The floor applies only to
    non-zero counts, so a single mention stays visible without inventing one.
    """
    html = render_concept_cloud(_timed_export())

    assert "const height = counts[i] === 0" in html
    assert "? 0 : Math.max(6, Math.round((counts[i] / peak) * 100));" in html
    # A concept with no per-period counts renders no strip at all.
    assert "if (peak === 0) return \"\";" in html


def test_edge_weight_reaches_the_viewer_and_sets_line_width() -> None:
    """Co-occurrence strength is drawn, not just exported (#555 item 4).

    `ConceptEdge.weight` has been populated since the exporter first collapsed
    relation rows to pairs; the viewer dropped it when building its link
    objects, so every constellation line was the same hairline regardless of
    whether the pair was named once or nine hundred times.
    """
    html = render_concept_cloud(_weighted_export())
    island = _extract_data_island(html)

    assert island["concept_edges"][0]["weight"] == 900
    # Carried onto the link the library actually draws...
    assert "weight: e.weight || 1," in html
    # ...and read by the width accessor, log-scaled for a long tail.
    assert "const weightWidth = w => 0.35 + Math.log1p(w) * 0.32;" in html
    assert "weightWidth(periodWeight(l))" in html
    # With a period selected, strength means strength *in that period*.
    assert "if (period === null) return l.weight || 1;" in html


def test_the_strength_filter_stays_hidden_when_every_edge_is_equal() -> None:
    """A slider whose every stop looks the same teaches the wrong lesson.

    Weight defaults to 1, so a bundle from a corpus with no repeated pairs has
    a real edge list and nothing to filter on. Showing the control there would
    invite a reader to drag it and conclude the map is broken.
    """
    shown = render_concept_cloud(_weighted_export())
    assert "if (maxWeight > 1) {" in shown

    # Hidden by default in the markup; revealed only by that guard.
    assert 'id="minweight-ctl" style="display:none"' in shown
    assert "weightCtl.style.display = \"\";" in shown

    # The filter and the period test are the same test one notch up.
    assert "if (l.kind === \"concept\" && periodWeight(l) < minWeight) return false;" in shown


# ─── "what changed" between two periods (issue #555 item 6) ─────────────────


def test_the_diff_control_is_wired_to_two_periods() -> None:
    """A ranked diff between two periods, viewer-only against `by_period`
    counts the bundle already carries -- no export or schema change."""
    html = render_concept_cloud(_timed_export())

    assert 'id="diff-ctl"' in html and 'id="diff-toggle"' in html
    assert 'id="diff-from"' in html and 'id="diff-to"' in html
    assert 'id="diffpanel"' in html
    assert "function buildDiffPanel()" in html
    # Reached from the control build, not defined and orphaned.
    assert "buildDiffPanel();" in html
    # Defaults to the two most recent periods: "what just changed" first.
    assert "fromSelect.value = PERIODS[PERIODS.length - 2];" in html
    assert "toSelect.value = PERIODS[PERIODS.length - 1];" in html


def test_the_diff_control_stays_hidden_with_fewer_than_two_periods() -> None:
    """A single period has nothing to compare; a bundle with no axis at all
    must not grow the control over nothing, same rule as the period slider."""
    html = render_concept_cloud(placeholder_export())

    assert 'id="diff-ctl" style="display:none"' in html
    assert "if (PERIODS.length < 2) return;" in html


def test_the_diff_panel_buckets_entered_left_and_moved() -> None:
    """Three buckets from one pair of counts, read the same way the sparkline
    and the period filter already read `by_period`: absent is 0, not missing."""
    html = render_concept_cloud(_timed_export())

    assert "if (a === 0 && b > 0) entered.push({ c, delta: b });" in html
    assert "else if (a > 0 && b === 0) left.push({ c, delta: a });" in html
    assert "else if (a > 0 && b > 0 && a !== b) moved.push({ c, delta: b - a });" in html
    # Ranked, not just bucketed.
    assert "entered.sort((x, y) => y.delta - x.delta);" in html
    assert "moved.sort((x, y) => Math.abs(y.delta) - Math.abs(x.delta));" in html


def test_a_diff_row_selects_its_concept_on_the_map() -> None:
    """The panel is a way *in* to the map, not a separate report -- clicking a
    row reuses the same selection path the search box does."""
    html = render_concept_cloud(_timed_export())

    assert "selectConceptById = id => {" in html
    # The search box picks through the same shared path, not a copy of it.
    assert "selectConceptById(node.id);" in html
    assert 'row.addEventListener("click", () => selectConceptById(row.dataset.id)));' in html


def test_the_sky_backdrop_does_not_depend_on_the_three_namespace() -> None:
    """The vendored 3d-force-graph build does not expose THREE, so the 3D
    starfield never runs there and the page was a flat dark rectangle. The 2D
    backdrop is drawn unconditionally, outside the `if (THREE)` block."""
    html = render_concept_cloud(_timed_export())

    assert '<canvas id="backdrop"' in html
    call = html.index('drawBackdrop(document.getElementById("backdrop"));')
    assert call < html.index("if (THREE) {", call)


def test_nodes_are_smooth_lit_balls_even_without_the_three_namespace() -> None:
    """Without THREE the library's own sphere is the node: its default 8
    segments read as a faceted blob, so the page asks for a fine mesh and
    lights it from the side rather than straight down."""
    html = render_concept_cloud(_timed_export())

    assert ".nodeResolution(32)" in html
    assert "light.position.set(-0.6, 0.8, 1);" in html


def test_three_is_inlined_before_the_graph_library_so_stars_get_glow_and_labels() -> None:
    """3d-force-graph only uses the real `window.THREE` when it exists at load,
    and the glow, labels and fog are built from it; without it the page falls
    back to plain spheres. So three.js must be inlined first, and as a global."""
    html = render_concept_cloud(_timed_export())

    assert "/*__CONCEPT_CLOUD_THREE__*/" not in html
    assert html.startswith("<!DOCTYPE html>")
    three = html.index("var THREE=")
    assert three < html.index("window.THREE?window.THREE:")  # the library reads it at load
    assert "Timer" in html[three : three + 800_000]  # r179+, which the library needs


def test_concept_positions_are_spaced_out_at_load_not_in_the_bundle() -> None:
    """Spacing is a drawing concern: the export keeps one coordinate system with
    the DAG plane, and the viewer scales the baked positions when it pins them."""
    html = render_concept_cloud(_timed_export())

    assert "node.fx = c.position.x * SPACING;" in html
    assert "node.fz = c.position.z * SPACING;" in html


def test_the_search_box_suggests_matching_concepts_as_you_type() -> None:
    """Typing lists ranked matches under the box instead of flying the camera to
    the first hit on every keystroke; a pick (click or Enter) selects. Names come
    from the bundle, so rows are built with textContent, never innerHTML."""
    html = render_concept_cloud(_timed_export())

    assert '<ul id="suggest" role="listbox"></ul>' in html
    assert "const findSuggestions = q => nodes" in html
    assert 'e.key === "Enter" && activeRow >= 0' in html
    assert "name.textContent = n.name;" in html
    assert "suggestList.innerHTML" not in html


def test_an_unchanged_pair_of_periods_says_so_rather_than_an_empty_panel() -> None:
    html = render_concept_cloud(_timed_export())

    assert '<span class="empty">No change between ${esc(from)} and ${esc(to)}.</span>' in html


# ─── ego view: "what does X name" (issue #555 item 5) ───────────────────────


def test_focus_hides_everything_outside_the_selected_constellation() -> None:
    """Dimming answers "where is X"; on a dense map only hiding answers "what
    does X name". The card offers it, and it hides concepts only -- the dbt
    plane stays governed by lineage mode."""
    html = render_concept_cloud(placeholder_export())

    assert '"Show the whole map" : "Focus on its constellation"' in html
    dag_rule = html.index('if (n.kind === "dag") return lineageMode;')
    focus_rule = html.index("if (focus && !ego.has(n.id)) return false;")
    assert dag_rule < focus_rule


def test_the_focused_constellation_follows_the_period_and_strength_filter() -> None:
    """A pair not named together in the selected period, or below the strength
    filter, draws no line -- so its far end is not part of what the star names
    right now, and focus must hide it rather than float it alone."""
    html = render_concept_cloud(_weighted_export())

    assert 'if (l.kind !== "concept" || periodWeight(l) < minWeight) return;' in html
    # Recomputed on every refresh, which every period/strength change goes through.
    assert "if (!selected) focus = false;\n        recomputeEgo();" in html


def test_focus_reframes_the_camera_on_what_it_shows() -> None:
    """Five stars seen from the whole-map distance are five specks. Leaving
    focus by clearing the selection reframes on the whole map."""
    html = render_concept_cloud(placeholder_export())

    assert "Graph.zoomToFit(600, 60, n => nodeVisible(n))" in html
    assert "if (wasFocused) fitView();" in html


# ─── v6: reach the source (issue #555 item 7, #678) ─────────────────────────


def _sourced_export() -> ConceptCloudExport:
    from stel.concept_cloud.schema import SourceAccess

    return placeholder_export().model_copy(
        update={"source_access": SourceAccess(model="sec_context_chunks")}
    )


def test_a_bundle_declares_no_context_model_by_default() -> None:
    """The affordance is opt-in. Without `--context-model` the artifact is
    what v5 produced: no key in the island, and nothing for the viewer to
    gate on."""
    island = _extract_data_island(render_concept_cloud(placeholder_export()))
    assert island["source_access"] is None


def test_the_declared_context_model_reaches_the_bundle_and_the_viewer() -> None:
    html = render_concept_cloud(_sourced_export())
    island = _extract_data_island(html)
    assert island["source_access"] == {"model": "sec_context_chunks"}
    assert "DATA.source_access?.model" in html


def test_no_sentence_is_in_the_artifact_only_the_model_name() -> None:
    """The whole reason the sentence is fetched on click: an artifact that is
    emailed around carries aggregates and a model name, never governed
    document text. The bundle has exactly one string from the serving side."""
    island = _extract_data_island(render_concept_cloud(_sourced_export()))
    assert list(island["source_access"]) == ["model"]
    assert "snippet" not in json.dumps(island)


def test_the_source_button_is_gated_on_a_same_origin_probe() -> None:
    """A shared artifact must not offer a button that cannot work, so the
    bundle declaring a model is necessary but not sufficient: the viewer asks
    whether anything is serving it first."""
    html = render_concept_cloud(_sourced_export())
    assert "function probeSource()" in html
    assert '"/_stel/source/health"' in html
    # The renderer returns nothing at all until the probe has answered.
    assert 'if (!sourceReady || node.kind !== "concept") return "";' in html
    assert 'class="srcbtn">Show me a sentence' in html


def test_the_card_says_whether_a_sentence_was_linked_or_text_matched() -> None:
    """"Linked to FERC" and "contains the word FERC" are different claims
    about the corpus, and the card reports which one it got."""
    html = render_concept_cloud(_sourced_export())
    assert 'got.scope === "term"' in html
    assert '"linked to "' in html
    assert '"text match on its name"' in html


def test_the_fetched_sentence_is_escaped_before_it_becomes_markup() -> None:
    """A snippet is warehouse document text and the card is innerHTML. The
    JSON island cannot carry it -- it arrives over fetch -- so `esc` is the
    only guard there is."""
    html = render_concept_cloud(_sourced_export())
    assert "esc(got.snippet)" in html
    assert "${got.snippet}" not in html
    assert "esc(got.message)" in html


def test_a_fetched_sentence_is_never_persisted() -> None:
    """Fetching on click is what keeps governed text from coming to rest. A
    cache in browser storage would undo that for every reader of the page,
    so the viewer uses none at all."""
    html = render_concept_cloud(_sourced_export())
    for api in ("localStorage", "sessionStorage", "indexedDB", "document.cookie"):
        assert api not in html, api
    # In-memory for the page view, and that is the whole cache.
    assert "const SENTENCES = new Map();" in html


def test_cli_concept_cloud_refuses_serve_without_a_context_model() -> None:
    """Refused before the export, which reads the warehouse and can run for
    hours: being told the flags do not combine is worth nothing afterwards."""
    from click.testing import CliRunner

    from stel.cli import cli

    result = CliRunner().invoke(cli, ["concept-cloud", "--demo", "--serve"])
    assert result.exit_code != 0
    assert "--context-model" in result.output


def test_cli_concept_cloud_takes_the_documented_reach_the_source_flags() -> None:
    """The reference's reach-the-source example is one command a reader
    copies; the `-o` incident above is what happens when a documented flag
    does not exist."""
    from click.testing import CliRunner

    from stel.cli import cli

    help_text = CliRunner().invoke(cli, ["concept-cloud", "--help"]).output
    for flag in ("--context-model", "--serve", "--port"):
        assert flag in help_text, flag


def test_cli_concept_cloud_refuses_reach_the_source_on_a_built_in_bundle() -> None:
    """The built-in bundles return before the export runs, so either flag
    passed with one would silently do nothing -- and their concepts are
    samples no project's index contains. Both spellings are refused."""
    from click.testing import CliRunner

    from stel.cli import cli

    for args in (
        ["--demo", "--context-model", "m"],
        ["--demo", "--serve", "--context-model", "m"],
        ["--placeholder", "--context-model", "m"],
    ):
        result = CliRunner().invoke(cli, ["concept-cloud", *args])
        assert result.exit_code != 0, args
        assert "--placeholder or --demo" in result.output, args
