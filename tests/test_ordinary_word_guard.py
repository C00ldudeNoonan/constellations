"""Entity names that are also ordinary words (issue #1158, ADR-0112)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml
from pydantic import ValidationError

from stel.adapters import parse_warehouse_config
from stel.concept_cloud.export import build_concept_cloud
from stel.concept_cloud.schema import DagPlane
from stel.config.loader import ConfigError
from stel.config.model import ModelConfig, TransformConfig
from stel.config.project import ProjectConfig
from stel.config.vocabulary import Vocabulary, VocabularyTerm
from stel.entity_link_options import AliasTableResolverOptions, parse_entity_link_options
from stel.link_contracts import (
    LINK_TRANSFORM_MODULE,
    LinkContractError,
    count_guarded_aliases,
    validate_link_project_contracts,
)
from stel.ordinary_words import BUNDLED_WORDS, OrdinaryWords, load_ordinary_words
from stel.text.transforms import link_entities
from stel.transforms import ReferenceDep, TransformContext
from stel.versioning import compute_model_code_version

_ALIASES = pl.DataFrame(
    [
        ("LOW", "ticker", "LOW"),
        ("Lowe's", "ticker", "LOW"),
        ("NOW", "ticker", "NOW"),
        ("ServiceNow", "ticker", "NOW"),
        ("ALL", "ticker", "ALL"),
        ("Allstate", "ticker", "ALL"),
        ("AAPL", "ticker", "AAPL"),
        ("Apple Inc", "company", "320193"),
        ("Target", "company", "27419"),
    ],
    schema=["alias", "entity_namespace", "canonical_id"],
    orient="row",
)
_MARKERS: dict[str, Any] = {
    "prefixes": ["$", "NYSE:", "NYSE: "],
    "parentheses": True,
    "documents": "documents",
}
_GUARDED: dict[str, Any] = {
    "namespace_rules": {"ticker": {"ordinary_word_guard": "require_context"}},
    "context_markers": _MARKERS,
}


def _detect(texts: dict[str, str], *names: str) -> pl.DataFrame:
    """A dictionary detector that ignores case, as in the issue."""
    wanted = names or tuple(_ALIASES["alias"].to_list())
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(n) for n in sorted(wanted, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    return pl.DataFrame(
        [
            (f"{doc}:{m.start()}", doc, m.group(), "ORG", m.start(), m.end())
            for doc, text in texts.items()
            for m in pattern.finditer(text)
        ],
        schema={
            "entity_id": pl.String,
            "document_id": pl.String,
            "entity_text": pl.String,
            "label": pl.String,
            "start": pl.Int64,
            "end": pl.Int64,
        },
        orient="row",
    )


def _link(
    texts: dict[str, str],
    options: dict[str, Any],
    *,
    mentions: pl.DataFrame | None = None,
    aliases: pl.DataFrame = _ALIASES,
    project_dir: Path = Path("."),
) -> pl.DataFrame:
    merged = {"mentions": "mentions", "aliases": "aliases", **options}
    deps = {"mentions": _detect(texts) if mentions is None else mentions, "aliases": aliases}
    if "documents" in options.get("context_markers", {}):
        deps["documents"] = pl.DataFrame(
            {"document_id": list(texts), "text": list(texts.values())}
        )
    ctx = TransformContext(
        project_dir=project_dir,
        profile_name="test",
        target_name="dev",
        warehouse=parse_warehouse_config(
            {"type": "duckdb", "path": "./test.duckdb", "schema": "main"}
        ),
        llm=None,
        options=merged,
    )
    return link_entities.run(deps, ctx)


def _outcomes(frame: pl.DataFrame) -> list[tuple[str, str, str | None]]:
    """(mention, status, canonical ID) in text order."""
    return [
        (row["mention_id"], row["status"], row["canonical_id"])
        for row in frame.sort("document_id", "start").iter_rows(named=True)
    ]


# --- without the options, nothing moves --------------------------------------


def _model(options: dict[str, Any], *, aliases: str = "aliases") -> ModelConfig:
    return ModelConfig(
        name="links",
        transform=TransformConfig(
            type="python",
            module=LINK_TRANSFORM_MODULE,
            options={"mentions": "mentions", "aliases": aliases, **options},
        ),
    )


def _project(**fields: Any) -> ProjectConfig:
    return ProjectConfig(name="p", profile="p", **fields)


def test_a_model_without_the_options_keeps_its_code_version(tmp_path: Path) -> None:
    """The digest master computed before these options existed. If it moves, every
    project that links entities re-links its corpus on upgrade."""
    version = compute_model_code_version(_model({}), _project(), tmp_path)

    assert version == "ee143b84abf1c873862e144122bc690a"


def test_a_model_without_the_options_keeps_its_columns_and_links() -> None:
    texts = {"d": "Prices hit a new low."}

    plain = _link(texts, {})

    assert "status_reason" not in plain.columns
    assert "held_canonical_id" not in plain.columns
    assert _outcomes(plain) == [("d:17", "matched", "LOW")]
    # `warn` and an explicit `off` say more or nothing; they link the same.
    for guard in ("warn", "off", False):
        assert _link(texts, {"ordinary_word_guard": guard}).equals(plain)


def test_the_word_list_moves_only_the_models_it_decides(tmp_path: Path) -> None:
    words = tmp_path / "words.txt"

    def versions() -> list[str]:
        return [
            compute_model_code_version(
                _model({"ordinary_word_guard": guard, "ordinary_words": "words.txt"}),
                _project(),
                tmp_path,
            )
            for guard in ("warn", "require_context")
        ]

    words.write_text("low\n", encoding="utf-8")
    before = versions()
    words.write_bytes(b"# a comment\r\nLOW\r\n")
    assert versions() == before
    words.write_text("low\nnow\n", encoding="utf-8")
    after = versions()

    assert after[0] == before[0]
    assert after[1] != before[1]


# --- per-namespace match rules -----------------------------------------------


def test_one_model_matches_tickers_exactly_and_companies_normalized() -> None:
    texts = {"d": "apple inc said its low was in; AAPL"}

    links = _link(texts, {"namespace_rules": {"ticker": {"match_methods": ["exact"]}}})

    assert _outcomes(links) == [
        ("d:0", "matched", "320193"),
        ("d:19", "unmatched", None),
        ("d:31", "matched", "AAPL"),
    ]


def test_case_sensitive_still_folds_width_and_whitespace() -> None:
    mentions = pl.DataFrame(
        {
            "entity_id": ["wide", "spaced", "lower"],
            "document_id": ["d"] * 3,
            "entity_text": ["ＡＡＰＬ", " AAPL ", "aapl"],
            "label": ["ORG"] * 3,
            "start": [0, 10, 20],
            "end": [4, 16, 24],
        }
    )

    links = _link({}, {"case_sensitive": True}, mentions=mentions)

    assert dict(zip(links["mention_id"], links["status"], strict=True)) == {
        "wide": "matched",
        "spaced": "matched",
        "lower": "unmatched",
    }


# --- require_context ---------------------------------------------------------


def test_an_upper_case_heading_is_held_back_where_case_alone_is_not_enough() -> None:
    texts = {"d": "52-WEEK LOW REACHED"}
    exact = {"match_methods": ["exact"], "case_sensitive": True}

    by_case = _link(texts, {"namespace_rules": {"ticker": exact}})
    guarded = _link(
        texts,
        {"namespace_rules": {"ticker": {**exact, "ordinary_word_guard": "require_context"}}},
    )

    assert _outcomes(by_case) == [("d:8", "matched", "LOW")]
    (row,) = guarded.to_dicts()
    assert (row["status"], row["canonical_id"]) == ("ambiguous", None)
    assert row["status_reason"] == "ordinary_word_without_context"
    assert row["held_canonical_id"] == "LOW"
    assert row["entity_namespace"] == "ticker"


@pytest.mark.parametrize(
    ("text", "linked"),
    [
        ("We bought $LOW today", True),
        ("We bought (NYSE: LOW) today", True),
        ("We bought NYSE:LOW today", True),
        ("We bought ANYSE:LOW today", False),
        ("We bought NASDAQ:LOW today", False),
        ("Apple Inc (LOW) rose", True),
        ("Prices (low) fell", False),
        ("Target (LOW) is a word before a word", False),
        ("Target said (a low bar)", False),
        ("Target fell to a low", False),
    ],
)
def test_only_a_declared_marker_beside_the_mention_counts(text: str, linked: bool) -> None:
    links = _link({"d": text}, _GUARDED).filter(pl.col("start") == text.upper().index("LOW"))

    assert links["status"].to_list() == ["matched" if linked else "ambiguous"]


@pytest.mark.parametrize("mention", ["$LOW", "(NYSE: LOW)", "(NYSE:LOW)"])
def test_a_marker_inside_the_mention_text_needs_no_documents(mention: str) -> None:
    mentions = pl.DataFrame(
        {
            "entity_id": ["m"],
            "document_id": ["d"],
            "entity_text": [mention],
            "label": ["ORG"],
            "start": [0],
            "end": [len(mention)],
        }
    )
    markers = {"prefixes": ["$", "NYSE:", "NYSE: "]}

    links = _link(
        {}, {"ordinary_word_guard": "require_context", "context_markers": markers},
        mentions=mentions,
    )

    assert _outcomes(links) == [("m", "matched", "LOW")]


def test_another_name_of_the_entity_vouches_only_in_its_own_document() -> None:
    texts = {
        "a": "Lowe's reported. Analysts like LOW.",
        "b": "The index set a low.",
        "c": "Allstate reported; rates are low.",
    }

    links = _link(texts, {"ordinary_word_guard": "require_context"})

    held = links.filter(pl.col("status_reason").is_not_null())
    assert held["document_id"].to_list() == ["b", "c"]
    assert links.filter(pl.col("mention_id") == "a:31")["canonical_id"].to_list() == ["LOW"]


def test_flagged_aliases_do_not_vouch_for_each_other() -> None:
    """Neither two flagged names of one entity, nor one that a marker linked."""
    aliases = pl.DataFrame(
        {
            "alias": ["LOW", "HOME"],
            "entity_namespace": ["ticker"] * 2,
            "canonical_id": ["LOW"] * 2,
        }
    )
    texts = {"two": "home prices are low", "marked": "$LOW rose from its low"}

    links = _link(texts, _GUARDED, mentions=_detect(texts, "low", "home"), aliases=aliases)

    assert _outcomes(links) == [
        ("marked:1", "matched", "LOW"),
        ("marked:19", "ambiguous", None),
        ("two:0", "ambiguous", None),
        ("two:16", "ambiguous", None),
    ]


def test_an_alias_with_two_meanings_does_not_vouch() -> None:
    aliases = pl.DataFrame(
        {
            "alias": ["LOW", "Lowe", "Lowe"],
            "entity_namespace": ["ticker"] * 3,
            "canonical_id": ["LOW", "LOW", "LOWE.OTHER"],
        }
    )
    texts = {"d": "Lowe at a low"}

    links = _link(
        texts,
        {"ordinary_word_guard": "require_context"},
        mentions=_detect(texts, "Lowe", "low"),
        aliases=aliases,
    )

    assert links.filter(pl.col("start") == 10)["status_reason"].to_list() == [
        "ordinary_word_without_context"
    ]


def test_a_short_alias_is_held_back_with_its_own_reason() -> None:
    texts = {"d": "AAPL"}
    options = {"ordinary_word_guard": "require_context", "min_alias_chars": 5}

    assert _link(texts, options)["status_reason"].to_list() == ["short_alias_without_context"]
    assert _link(texts, {**options, "min_alias_chars": 4})["status"].to_list() == ["matched"]


def test_on_ambiguity_error_is_for_ties_and_not_for_held_back_mentions() -> None:
    options = {"ordinary_word_guard": "require_context", "on_ambiguity": "error"}

    assert _link({"d": "a new low"}, options)["status"].to_list() == ["ambiguous"]


def test_a_held_back_tie_keeps_one_row_per_candidate() -> None:
    aliases = pl.DataFrame(
        {
            "alias": ["LOW", "LOW"],
            "entity_namespace": ["ticker"] * 2,
            "canonical_id": ["LOW", "LOW.L"],
        }
    )

    links = _link({"d": "a low"}, {"ordinary_word_guard": "require_context"}, aliases=aliases)

    assert links["held_canonical_id"].to_list() == ["LOW", "LOW.L"]
    assert links["entity_link_id"].n_unique() == 2


def test_offsets_into_another_text_are_reported_and_give_no_evidence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mentions = _detect({"d": "Falling  LOW"})

    # The `$` in this text is beside another name, at the offsets of `LOW`.
    with caplog.at_level(logging.WARNING):
        links = _link({"d": "Falling $XYZ"}, _GUARDED, mentions=mentions)

    assert links["status"].to_list() == ["ambiguous"]
    assert "1 of 1 mentions are not at their offsets in 'documents'" in caplog.text


def test_two_texts_for_one_document_fail() -> None:
    texts = pl.DataFrame({"document_id": ["d", "d"], "text": ["a low", "b low"]})
    options = {"mentions": "mentions", "aliases": "aliases", **_GUARDED}
    ctx = TransformContext(
        project_dir=Path("."),
        profile_name="test",
        target_name="dev",
        warehouse=parse_warehouse_config(
            {"type": "duckdb", "path": "./test.duckdb", "schema": "main"}
        ),
        llm=None,
        options=options,
    )

    with pytest.raises(ValueError, match="more than one row"):
        link_entities.run(
            {"mentions": _detect({"d": "a low"}), "aliases": _ALIASES, "documents": texts}, ctx
        )


def test_warn_names_an_alias_tables_words_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        _link({"d": "a low"}, {"namespace_rules": {"ticker": {"ordinary_word_guard": "warn"}}})

    # `Target` is a listed word too, in a namespace the guard does not cover.
    assert "3 aliases in 'aliases'" in caplog.text
    assert "ALL, LOW, NOW." in caplog.text


# --- a reader of `ambiguous` does not see the entity ---------------------------


def test_a_star_map_does_not_draw_a_held_back_mention() -> None:
    """The map keeps `ambiguous` rows by default, so a canonical ID on a held-back
    one would draw the entity it was held back from."""
    texts = {"d": "AAPL at a new low"}
    links = _link(texts, {"ordinary_word_guard": "require_context"})

    cloud = build_concept_cloud(project="p", links=links, dag_plane=DagPlane(nodes=()))

    assert [concept.canonical_id for concept in cloud.concepts] == ["AAPL"]
    assert cloud.coverage is not None
    assert cloud.coverage.unmatched_mentions == 1


def test_a_mention_linked_in_one_namespace_is_not_counted_as_unmatched() -> None:
    aliases = pl.DataFrame(
        {
            "alias": ["LOW", "LOW"],
            "entity_namespace": ["ticker", "company"],
            "canonical_id": ["LOW", "60667"],
        }
    )
    rules = {"ticker": {"ordinary_word_guard": "require_context"}}
    links = _link({"d": "a low"}, {"namespace_rules": rules}, aliases=aliases)

    cloud = build_concept_cloud(project="p", links=links, dag_plane=DagPlane(nodes=()))

    assert links["status"].to_list() == ["matched", "ambiguous"]
    assert cloud.coverage is not None
    assert cloud.coverage.unmatched_mentions == 0


# --- the word list -----------------------------------------------------------


def test_the_bundled_list_covers_the_issues_examples_and_records_its_licence() -> None:
    words = load_ordinary_words(None, Path("."))

    for name in ("LOW", "NOW", "ALL", "IT", "ON", "ARE"):
        assert words.flag(name, None) == "ordinary_word", name
    for name in ("AAPL", "MSFT", "ServiceNow", "Now Foods"):
        assert words.flag(name, None) is None, name
    header = BUNDLED_WORDS.read_text(encoding="utf-8").split("\na\n")[0]
    assert "Source: written by hand for stel" in header
    assert "Licence: MIT" in header


def test_a_project_list_replaces_the_bundled_one(tmp_path: Path) -> None:
    (tmp_path / "words.txt").write_bytes("\ufeffniedrig\n# Kommentar\n".encode())

    assert load_ordinary_words("words.txt", tmp_path) == OrdinaryWords(frozenset({"niedrig"}))


@pytest.mark.parametrize(
    ("configured", "message"),
    [
        ("../outside.txt", "outside the project directory"),
        ("missing.txt", "Could not inspect"),
        ("empty.txt", "has no entries"),
        ("latin.txt", "not UTF-8"),
    ],
)
def test_a_bad_word_list_fails_at_compile(
    tmp_path: Path, configured: str, message: str
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (tmp_path / "outside.txt").write_text("low\n", encoding="utf-8")
    (project_dir / "empty.txt").write_text("# nothing\n", encoding="utf-8")
    (project_dir / "latin.txt").write_bytes("für\n".encode("latin-1"))
    model = _model({"ordinary_word_guard": "warn", "ordinary_words": configured})

    with pytest.raises(LinkContractError, match=message) as caught:
        validate_link_project_contracts([model], _project(), project_dir)

    assert caught.value.path == ("transform", "options", "ordinary_words")
    assert isinstance(caught.value.__cause__, ConfigError)


# --- options -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"ordinary_word_guard": True}, "require_context"),
        ({"ordinary_words": "w.txt"}, "need `ordinary_word_guard"),
        ({"min_alias_chars": 3}, "need `ordinary_word_guard"),
        ({"ordinary_word_guard": "warn", "min_alias_chars": 0}, "greater than or equal"),
        ({"ordinary_word_guard": "warn", "min_alias_chars": True}, "integer"),
        (
            {"ordinary_word_guard": "warn", "context_markers": {"prefixes": ["$"]}},
            "`warn` changes no link",
        ),
        ({"namespace_rules": {"t": {}}}, "at least one option"),
        ({"namespace_rules": {"t": {"match_methods": []}}}, "must not be empty"),
        ({"namespace_rules": {"t": {"min_alias_chars": 3}}}, "guard is off"),
        ({"ordinary_word_guard": "require_context", "context_markers": {}}, "must set"),
        (
            {
                "ordinary_word_guard": "require_context",
                "context_markers": {"parentheses": True},
            },
            "needs `documents`",
        ),
        ({**_GUARDED, "start_field": None}, "needs start_field and end_field"),
        (
            {**_GUARDED, "context_markers": {**_MARKERS, "documents": "mentions"}},
            "a different model",
        ),
        (
            {"resolver": "fuzzy", "threshold": 0.5, "ordinary_word_guard": "warn"},
            "Extra inputs",
        ),
    ],
)
def test_options_that_could_do_nothing_are_refused(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        parse_entity_link_options({"mentions": "mentions", "aliases": "aliases", **options})


def test_the_documents_model_is_a_dependency_scoped_to_its_document() -> None:
    options = {"mentions": "mentions", "aliases": "aliases", **_GUARDED}

    assert link_entities.declared_dependencies(options) == ("mentions", "aliases", "documents")
    assert link_entities.declared_incremental_contract(options).reference_deps == (
        "aliases",
        ReferenceDep("documents", join_key="document_id"),
    )


# --- the count a plan prints -------------------------------------------------


def _tickers() -> ProjectConfig:
    terms = [
        VocabularyTerm(label="LOW", aliases=["Lowe's"]),
        VocabularyTerm(label="NOW", aliases=["ServiceNow"]),
        VocabularyTerm(label="AAPL"),
    ]
    return _project(vocabularies={"ticker": Vocabulary(terms=terms)})


def test_a_vocabularys_flagged_aliases_are_counted_and_named(tmp_path: Path) -> None:
    model = _model({"ordinary_word_guard": "warn"}, aliases="vocab.ticker")

    count = count_guarded_aliases(model, _tickers(), tmp_path)

    assert count is not None
    assert count.to_dict() == {
        "vocabulary": "vocab.ticker",
        "guard": "warn",
        "aliases": 5,
        "flagged": 2,
        "flagged_aliases": ["LOW", "NOW"],
    }
    assert count.describe() == (
        "ordinary-word guard (warn): 2 of 5 aliases in vocab.ticker flagged: LOW, NOW"
    )


def test_an_alias_tables_count_is_unknown_and_not_zero(tmp_path: Path) -> None:
    count = count_guarded_aliases(
        _model({"ordinary_word_guard": "require_context"}), _tickers(), tmp_path
    )

    assert count is not None
    assert count.to_dict()["flagged"] is None
    assert "aliases in aliases not counted" in count.describe()


def test_a_model_with_no_guard_has_no_count(tmp_path: Path) -> None:
    assert count_guarded_aliases(_model({}), _tickers(), tmp_path) is None
    assert (
        count_guarded_aliases(_model({}, aliases="vocab.ticker"), _tickers(), tmp_path) is None
    )


def test_a_rule_for_a_namespace_the_vocabulary_is_not_is_refused(tmp_path: Path) -> None:
    rules = {"tickers": {"ordinary_word_guard": "warn"}}
    model = _model({"namespace_rules": rules}, aliases="vocab.ticker")

    with pytest.raises(LinkContractError, match=r"\['tickers'\].*namespace 'ticker'"):
        validate_link_project_contracts([model], _tickers(), tmp_path)


# --- the effect, on a small corpus written for this test ------------------------

# `[LOW]` marks a true mention of the entity; every other hit is only the word.
_CORPUS = {
    "headline": "52-WEEK LOW REACHED AS ALL SECTORS FALL",
    "market": "Rates are low now. All sectors fell, and the low held for now.",
    "earnings": "[Lowe's] beat estimates. [LOW] rose 3%, from a low in May.",
    "ticker": "Buying $[LOW] and $[NOW] here; volume is low for now.",
    "exchange": "The insurer (NYSE: [ALL]) said all claims are paid.",
    "software": "[ServiceNow] guided up. [NOW] is a buy, all analysts agree.",
    "bare": "Added [ALL] and [NOW] to the book.",
    "plain": "[AAPL] is flat now.",
}


def _corpus() -> tuple[dict[str, str], set[str]]:
    texts: dict[str, str] = {}
    true_mentions: set[str] = set()
    for doc, marked in _CORPUS.items():
        text = ""
        for part in re.split(r"(\[[^\]]+\])", marked):
            if part.startswith("["):
                true_mentions.add(f"{doc}:{len(text)}")
                part = part[1:-1]
            text += part
        texts[doc] = text
    return texts, true_mentions


@pytest.mark.parametrize(
    ("options", "right", "wrong"),
    [
        ({}, 10, 13),
        ({"match_methods": ["exact"]}, 10, 2),
        ({"ordinary_word_guard": "require_context"}, 5, 1),
        (_GUARDED, 8, 1),
        ({**_GUARDED, "match_methods": ["exact"]}, 8, 0),
    ],
    ids=["default", "exact", "guard", "guard-markers", "guard-markers-exact"],
)
def test_right_and_wrong_links_on_a_small_corpus(
    options: dict[str, Any], right: int, wrong: int
) -> None:
    texts, true_mentions = _corpus()

    links = _link(texts, options)

    linked = set(links.filter(pl.col("status") == "matched")["mention_id"])
    assert (len(linked & true_mentions), len(linked - true_mentions)) == (right, wrong)
    # Nothing vanishes: each mention that did not link has a row that says so.
    assert set(links["mention_id"]) == set(_detect(texts)["entity_id"])


def test_the_documented_example_parses() -> None:
    reference = Path(__file__).resolve().parents[1] / "docs" / "reference.md"
    section = reference.read_text(encoding="utf-8").split("#### Names that are also ordinary words")
    block = section[1].split("```yaml\n")[1].split("```")[0]
    (model,) = yaml.safe_load(block)

    options = parse_entity_link_options(model["transform"]["options"])

    assert isinstance(options, AliasTableResolverOptions)
    assert options.rule_for("ticker").guard == "require_context"
    assert options.rule_for("cik").guard == "off"
