"""`stel compile --check-models`: is each routed NLP model installed, and does
it report the language its route expects? (issue #1030, ALE-801).

Compile already rejects an unknown provider, a missing capability and an
unsupported language (issue #222). A model that is absent, or built for another
language, used to surface only when it loaded, after documents were read. The
preflight asks each provider's optional `check` hook instead, without loading
the model, and only when asked: plain compile must keep importing nothing from
the extras.

The spaCy hook runs for real against model directories written here (spaCy
reads a model directory's `meta.json` exactly as it reads a package's); other
providers are registered doubles. Nothing is downloaded.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from stel.cli import cli
from stel.model_checks import ModelCheck
from stel.text import nlp as nlp_core
from stel.text.nlp import NLPProvider, NLPTokenOptions, check_nlp_models
from stel.text.nlp_registry import (
    NLPModelSpec,
    NLPProviderRegistration,
    NLPProviderRegistryError,
    register_nlp_provider,
)

_ALL = frozenset(("tokens", "lemmas", "pos", "entities", "sentences"))
_ABSENT_MODEL = "xx_stel_absent_model"
_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "economic_nlp"


def _never_load(spec: NLPModelSpec) -> NLPProvider:
    raise AssertionError("the preflight must not load a model")


def _model_directory(root: Path, language: str) -> Path:
    directory = root / f"model_{language}"
    directory.mkdir()
    (directory / "meta.json").write_text(
        json.dumps({"lang": language, "name": "core_test", "version": "0.0.1"}),
        encoding="utf-8",
    )
    return directory


# --- the spaCy hook ----------------------------------------------------------


def test_an_absent_spacy_model_gets_the_install_command_not_an_install() -> None:
    pytest.importorskip("spacy")

    problem = nlp_core._check_spacy(
        NLPModelSpec(model=_ABSENT_MODEL, language="en", disable=())
    )

    # The same sentence the loader and PII redaction raise (issue #1004).
    assert problem == (
        f"spaCy model '{_ABSENT_MODEL}' is not installed. "
        f"Run: python -m spacy download {_ABSENT_MODEL}"
    )


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ("en", None),
        ("de", "spaCy model '{model}' uses language 'de', but this route expects 'en'"),
    ],
    ids=["matching-language", "other-language"],
)
def test_an_installed_model_must_report_the_routes_language(
    tmp_path: Path, declared: str, expected: str | None
) -> None:
    pytest.importorskip("spacy")
    model = str(_model_directory(tmp_path, declared))

    problem = nlp_core._check_spacy(NLPModelSpec(model=model, language="en", disable=()))

    assert problem == (expected.format(model=model) if expected else None)


# --- the registry hook -------------------------------------------------------


def _options(provider: str, model: str = "m") -> NLPTokenOptions:
    return NLPTokenOptions.model_validate(
        {
            "language_routing": {
                "routes": {"en": {"provider": provider, "model": model}},
            }
        }
    )


def test_a_provider_without_the_hook_is_reported_unchecked_not_failed() -> None:
    register_nlp_provider(
        NLPProviderRegistration(
            name="nohook", loader=_never_load, capabilities=_ALL, languages=None
        )
    )

    checks = check_nlp_models(_options("nohook"))

    assert checks == [
        ModelCheck(
            "route 'en': nohook model 'm' (en)",
            "unchecked",
            "NLP provider 'nohook' has no model check; the model is checked when it loads",
        )
    ]


def test_the_hook_is_asked_about_each_route_with_its_expected_language() -> None:
    asked: list[NLPModelSpec] = []

    def check(spec: NLPModelSpec) -> str | None:
        asked.append(spec)
        return None if spec.model == "en-model" else f"install {spec.model}"

    register_nlp_provider(
        NLPProviderRegistration(
            name="hooked",
            loader=_never_load,
            capabilities=_ALL,
            languages=None,
            check=check,
        )
    )
    options = NLPTokenOptions.model_validate(
        {
            "language_routing": {
                "routes": {
                    "en": {"provider": "hooked", "model": "en-model"},
                    # a subtag route expects its primary language's model
                    "zh-cn": {"provider": "hooked", "model": "zh-model"},
                },
            }
        }
    )

    checks = check_nlp_models(options)

    assert [spec.language for spec in asked] == ["en", "zh"]
    assert [(check.status, check.detail) for check in checks] == [
        ("ready", "installed"),
        ("problem", "install zh-model"),
    ]


def test_a_hook_that_raises_reports_only_its_exception_type() -> None:
    def check(spec: NLPModelSpec) -> str | None:
        raise RuntimeError("token=sk-secret at C:/private/path")

    register_nlp_provider(
        NLPProviderRegistration(
            name="raises",
            loader=_never_load,
            capabilities=_ALL,
            languages=None,
            check=check,
        )
    )

    [result] = check_nlp_models(_options("raises"))

    assert result.status == "problem"
    assert result.detail == "NLP provider 'raises' model check failed [RuntimeError]"


def test_a_check_that_is_not_callable_is_rejected_at_registration() -> None:
    registration: Any = NLPProviderRegistration(
        name="badcheck",
        loader=_never_load,
        capabilities=_ALL,
        languages=None,
        check="not callable",  # ty: ignore[invalid-argument-type]
    )

    with pytest.raises(NLPProviderRegistryError, match="check must be callable"):
        register_nlp_provider(registration)


# --- `stel compile --check-models` -------------------------------------------


@pytest.fixture
def absent_model_project(tmp_path: Path) -> Path:
    """The economic_nlp example with its spaCy model renamed to one no
    environment has, so the result does not depend on what CI installed."""
    project = tmp_path / "economic_nlp"
    shutil.copytree(
        _EXAMPLE, project, ignore=shutil.ignore_patterns("target", "__pycache__")
    )
    renamed = 0
    for path in sorted((project / "models").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        if "model: en_core_web_sm" in text:
            renamed += 1
            path.write_text(
                text.replace("model: en_core_web_sm", f"model: {_ABSENT_MODEL}"),
                encoding="utf-8",
            )
    assert renamed, "the example no longer routes a spaCy model"
    return project


def test_check_models_gives_the_install_command_before_any_run(
    absent_model_project: Path,
) -> None:
    pytest.importorskip("spacy")

    result = CliRunner().invoke(
        cli, ["--project-dir", str(absent_model_project), "compile", "--check-models"]
    )

    assert result.exit_code == 2, result.output
    assert "Model preflight:" in result.output
    assert "model(s) not ready" in result.output
    assert (
        f"problem   model 'document_tokens' transform: spacy model '{_ABSENT_MODEL}' (en): "
        f"spaCy model '{_ABSENT_MODEL}' is not installed. "
        f"Run: python -m spacy download {_ABSENT_MODEL}"
    ) in result.output
    # a check, not a run: nothing was materialized
    assert not (absent_model_project / "target" / "stel.duckdb").exists()


# Runs the CLI as the console script does, then reports which extras it loaded.
_PROBE = """
import json, sys
import click
from stel.cli import cli

error = None
try:
    cli.main(args=json.loads(sys.argv[1]), prog_name="stel", standalone_mode=False)
except click.ClickException as exc:
    error = exc.format_message()
extras = ("spacy", "thinc", "presidio_analyzer", "presidio_anonymizer")
loaded = sorted(
    name for name in extras
    if any(m == name or m.startswith(name + ".") for m in sys.modules)
)
print(json.dumps({"loaded": loaded, "error": error}))
"""


def test_plain_compile_of_a_routed_project_imports_no_extra(
    absent_model_project: Path,
) -> None:
    """The done-when's second half, in a fresh interpreter so nothing an
    earlier test imported can hide a regression. Verified against a compile
    that ran the preflight unconditionally, which this test fails."""
    argv = ["--project-dir", str(absent_model_project), "compile"]

    completed = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(argv)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    probe = json.loads(completed.stdout.strip().splitlines()[-1])
    assert probe["loaded"] == [], "plain compile imported an optional extra"
    assert probe["error"] is None
