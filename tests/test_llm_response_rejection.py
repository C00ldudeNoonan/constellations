"""A provider response that fails stel's own type check (issue #849).

Two defects, one cause. A `date` field is requested from the provider as a free
JSON string, so whatever the model wrote reaches the cast to the declared type:

1. The cast failure used to be reported with the dataframe library's message,
   which quotes the offending values -- into `stel build` output,
   `target/run_results.json` and any log that echoed it. A model's text can be
   lifted from a source document, so a value is not safe to print.
2. The response was cached the moment the provider returned a mapping, before
   the shape check and the cast ran. With `llm.cache_path` set, run 2 replayed
   the rejected response for free and failed identically; only deleting the
   cache let the model succeed, discarding every paid response.

Everything runs against in-process fake providers: no network, no SDK.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import duckdb
import pytest
from click.testing import CliRunner

from stel.backends import get_backend
from stel.backends.llm_backend import (
    ResponseRejectedError,
    extract_fields_with_usage,
)
from stel.cli import cli
from stel.execution.contracts import RunError
from stel.providers import (
    BatchInferenceItem,
    BatchInferenceRequest,
    BatchInferenceResult,
    BatchJobStatus,
    InferenceProvider,
    InferenceRequest,
    InferenceResult,
    ProviderCredential,
    ProviderRuntimeOptions,
    ProviderUsage,
    register_inference_provider,
)
from stel.runner import run_project

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

MARKER = "RESPONSEMARKER_51c2 patient John Smith, SSN 078-05-1120"
INPUTS = 3


@register_inference_provider
class _SigningProvider(InferenceProvider):
    """Returns free text for `signed_on` on the second document, real dates elsewhere.

    One bad value among good ones is what makes the dataframe library infer a
    date format and then quote the value that does not fit (the incident).
    """

    provider_name = "signing-fake-849"
    implementation_version = "1"
    requires_credentials = False
    default_model = "fake-model"

    calls: ClassVar[int] = 0
    well_behaved: ClassVar[bool] = False

    @classmethod
    def reset(cls) -> None:
        cls.calls = 0
        cls.well_behaved = False

    def complete(
        self,
        request: InferenceRequest,
        *,
        credential: ProviderCredential | None,
        runtime: ProviderRuntimeOptions,
    ) -> InferenceResult:
        type(self).calls += 1
        bad = "body 1" in request.content and not type(self).well_behaved
        value = MARKER if bad else "2026-01-02"
        return InferenceResult(
            {"signed_on": value},
            usage=ProviderUsage(input_tokens=10, output_tokens=5),
        )


@register_inference_provider
class _RejectedBatchProvider(InferenceProvider):
    """A native-batch provider whose responses carry `MARKER`."""

    provider_name = "rejected-batch-fake-849"
    implementation_version = "1"
    requires_credentials = False
    default_model = "fake-model"
    supports_native_batch = True
    max_batch_requests = 10

    def complete(
        self,
        request: InferenceRequest,
        *,
        credential: ProviderCredential | None,
        runtime: ProviderRuntimeOptions,
    ) -> InferenceResult:
        raise AssertionError("batch path expected")

    def submit_batch(
        self,
        requests: Sequence[BatchInferenceRequest],
        *,
        credential: ProviderCredential | None,
        runtime: ProviderRuntimeOptions,
    ) -> str:
        return "job-0"

    def poll_batch(
        self,
        batch_id: str,
        *,
        credential: ProviderCredential | None,
        runtime: ProviderRuntimeOptions,
    ) -> BatchJobStatus:
        return BatchJobStatus(done=True, succeeded=INPUTS)

    def fetch_batch_results(
        self,
        batch_id: str,
        requests: Sequence[BatchInferenceRequest],
        *,
        credential: ProviderCredential | None,
        runtime: ProviderRuntimeOptions,
    ) -> BatchInferenceResult:
        return BatchInferenceResult(
            tuple(
                BatchInferenceItem(
                    request.request_id,
                    result=InferenceResult(
                        {"value": MARKER},
                        usage=ProviderUsage(input_tokens=10, output_tokens=5),
                    ),
                )
                for request in requests
            )
        )

    def cancel_batch(
        self,
        batch_id: str,
        *,
        credential: ProviderCredential | None,
        runtime: ProviderRuntimeOptions,
    ) -> None:
        return None


@pytest.fixture(autouse=True)
def _reset_provider() -> None:
    _SigningProvider.reset()


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "stel_project.yml").write_text(
        "name: p\nversion: '0.1.0'\nprofile: p\n", encoding="utf-8"
    )
    (project / "profiles.yml").write_text(
        "p:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n"
        "        schema: docs\n"
        "      llm:\n        cache_path: ./target/llm_cache.duckdb\n",
        encoding="utf-8",
    )
    (project / "sources").mkdir()
    (project / "sources" / "s.yml").write_text(
        "version: 2\nsources:\n  - name: documents\n    path: data\n"
        "    file_pattern: '*.json'\n",
        encoding="utf-8",
    )
    (project / "models").mkdir()
    (project / "models" / "m.yml").write_text(
        "version: 2\nmodels:\n"
        "  - name: registry\n    source: ref('documents')\n"
        "    extraction:\n      backend: json\n      options:\n        fields: [body]\n"
        "    materialization: incremental\n"
        "  - name: facts\n    depends_on: [ref('registry')]\n"
        "    llm:\n      input_field: body\n      prompt: p\n"
        "      provider: signing-fake-849\n      model: m\n"
        "      id_field: document_id\n      max_concurrent: 1\n"
        "    fields:\n      - {name: signed_on, type: date}\n"
        "    materialization: incremental\n",
        encoding="utf-8",
    )
    data = project / "data"
    data.mkdir()
    for index in range(INPUTS):
        (data / f"d{index}.json").write_text(
            json.dumps({"body": f"body {index}"}), encoding="utf-8"
        )
    run_project(project, select="registry")
    return project


def _cache_rows(project: Path) -> int:
    path = project / "target" / "llm_cache.duckdb"
    if not path.exists():
        return 0
    connection = duckdb.connect(str(path), read_only=True)
    try:
        row = connection.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
        assert row is not None
        return int(row[0])
    except duckdb.CatalogException:
        return 0
    finally:
        connection.close()


# --- the error names the model, the field and a count, never a value ----------


@pytest.mark.parametrize("command", ["run", "build"])
def test_a_rejected_value_never_reaches_output_artifacts_or_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, command: str
) -> None:
    project = _project(tmp_path)
    caplog.set_level(logging.DEBUG)

    result = CliRunner().invoke(
        cli, ["--project-dir", str(project), command, "--select", "facts"]
    )

    assert result.exit_code != 0
    results_file = project / "target" / "run_results.json"
    run_results = (
        results_file.read_text(encoding="utf-8") if results_file.exists() else ""
    )
    streams = [result.output, run_results, caplog.text]
    assert all("RESPONSEMARKER" not in text for text in streams)
    assert all("078-05-1120" not in text for text in streams)
    # The diagnosis a user needs survives: model, field, declared type, count.
    shown = result.output + run_results
    assert "llm model 'facts'" in shown
    assert "signed_on" in shown
    assert "date" in shown
    assert "1 of 1 row(s)" in shown


def test_the_raised_error_carries_no_value_or_chain(tmp_path: Path) -> None:
    project = _project(tmp_path)

    with pytest.raises(RunError) as raised:
        run_project(project, select="facts")

    error = raised.value
    assert "RESPONSEMARKER" not in str(error)
    chain: BaseException | None = error
    while chain is not None:
        assert "RESPONSEMARKER" not in str(chain)
        chain = chain.__cause__


# --- a rejected response is not cached --------------------------------------


def test_a_rejected_response_is_not_replayed_by_the_next_run(tmp_path: Path) -> None:
    project = _project(tmp_path)

    with pytest.raises(RunError):
        run_project(project, select="facts")
    # Every response the run paid for and accepted is cached; the rejected one
    # is not. Before the fix all of them were, the rejected one included.
    accepted = _cache_rows(project)
    assert accepted == _SigningProvider.calls - 1

    # The model now behaves. Before the fix the rejected input made zero
    # provider calls and failed identically from the cached rejection.
    calls_after_first = _SigningProvider.calls
    _SigningProvider.well_behaved = True
    results = run_project(project, select="facts")

    assert _SigningProvider.calls == calls_after_first + (INPUTS - accepted)
    facts = next(r for r in results if r.model_name == "facts")
    assert facts.rows_written == INPUTS
    assert facts.metrics["cache_hits"] == accepted


def test_a_response_that_passes_is_still_cached(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _SigningProvider.well_behaved = True

    run_project(project, select="facts")

    assert _cache_rows(project) == INPUTS


# --- the backend contract: interactive path ---------------------------------


def _reject_marker(fields: Mapping[str, Any]) -> None:
    if "RESPONSEMARKER" in str(fields.get("value")):
        raise RunError("rejected without quoting the value")


_SPEC = [{"name": "value", "type": "string"}]


def test_interactive_validation_runs_before_the_cache_write(tmp_path: Path) -> None:
    cache = tmp_path / "cache.duckdb"
    calls = 0

    def api(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal calls
        calls += 1
        return {"value": MARKER if calls == 1 else "fine"}, {}

    kwargs: dict[str, Any] = {
        "fields_spec": _SPEC,
        "provider": "deterministic",
        "cache_path": cache,
        "call_api": api,
        "validate": _reject_marker,
    }
    with pytest.raises(RunError, match="rejected without quoting"):
        extract_fields_with_usage("doc", **kwargs)
    fields, usage = extract_fields_with_usage("doc", **kwargs)

    assert fields == {"value": "fine"}
    assert (calls, usage["cache_hits"]) == (2, 0)


def test_a_rejected_cache_entry_is_evicted_and_the_provider_called_again(
    tmp_path: Path,
) -> None:
    """An entry an earlier release stored must not be replayed forever."""
    cache = tmp_path / "cache.duckdb"
    calls = 0

    def api(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal calls
        calls += 1
        return {"value": "fine"}, {}

    kwargs: dict[str, Any] = {
        "fields_spec": _SPEC,
        "provider": "deterministic",
        "cache_path": cache,
        "call_api": api,
    }
    # Plant a rejected entry exactly as the old code stored it.
    extract_fields_with_usage("doc", **kwargs)
    con = duckdb.connect(str(cache))
    con.execute("UPDATE llm_cache SET response_json = ?", [json.dumps({"value": MARKER})])
    con.close()

    fields, usage = extract_fields_with_usage("doc", validate=_reject_marker, **kwargs)

    assert fields == {"value": "fine"}
    assert (calls, usage["cache_hits"]) == (2, 0)

    # Evicted, not merely overwritten: when the fresh response is rejected too,
    # the planted entry must be gone rather than left to be replayed.
    con = duckdb.connect(str(cache))
    con.execute("UPDATE llm_cache SET response_json = ?", [json.dumps({"value": MARKER})])
    con.close()

    def bad_api(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"value": MARKER}, {}

    bad_kwargs: dict[str, Any] = {**kwargs, "call_api": bad_api}
    with pytest.raises(RunError):
        extract_fields_with_usage(
            "doc", validate=_reject_marker, **bad_kwargs
        )
    con = duckdb.connect(str(cache), read_only=True)
    try:
        assert con.execute("SELECT COUNT(*) FROM llm_cache").fetchone() == (0,)
    finally:
        con.close()


# --- the backend contract: batch path ---------------------------------------


def test_batch_validation_runs_before_the_cache_write(tmp_path: Path) -> None:
    docs = []
    for index in range(INPUTS):
        doc = tmp_path / f"doc{index}.txt"
        doc.write_text(f"body {index}", encoding="utf-8")
        docs.append(doc)
    cache = tmp_path / "cache.duckdb"
    options: dict[str, Any] = {
        "provider": "rejected-batch-fake-849",
        "fields": _SPEC,
        "cache_path": str(cache),
        "batch_poll_seconds": 0.1,
    }
    backend = get_backend("llm")

    rejected = backend.extract_batch_with_metrics(docs, options, validate=_reject_marker)

    assert all(isinstance(item, ResponseRejectedError) for item in rejected.items)
    assert all("RESPONSEMARKER" not in str(item) for item in rejected.items)
    # Billed even though rejected, so the budget still sees the spend.
    assert rejected.metrics["failed_api_calls"] == INPUTS
    con = duckdb.connect(str(cache), read_only=True)
    try:
        stored = con.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
    except duckdb.CatalogException:
        stored = (0,)
    finally:
        con.close()
    assert stored == (0,)
