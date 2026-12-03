from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Mapping
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

import duckdb

from ..budget import BudgetExceededError, BudgetGuard
from ..cache_files import harden_cache_files, private_cache_umask
from ..config.profile import DEFAULT_LLM_PROVIDER
from ..credentials import CredentialReference, CredentialReferenceError
from ..hashing import HASH_DIGEST_SIZE
from ..logging_setup import PROVIDER_DIAGNOSTICS_EXTRA
from ..providers import (
    PROVIDER_CONTRACT_VERSION,
    BatchInferenceItem,
    BatchInferenceRequest,
    BatchInferenceResult,
    InferenceFailure,
    InferenceProvider,
    InferenceRequest,
    InferenceResult,
    ProviderBatchError,
    ProviderCredential,
    ProviderError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderRuntimeOptions,
    ProviderUsage,
    get_inference_provider,
    profile_options_fingerprint,
    provider_error_debug_enabled,
    provider_request_error,
    redacted_exception_text,
    resolve_provider_model,
    sanitized_provider_error,
    validate_batch_job_id,
)
from .base import BaseBackend, BatchExtractionOutput, ExtractionResult, FieldsValidator
from .options import LLMBackendOptions, validate_llm_numeric_options
from .registry import register

log = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "You extract structured fields from documents. "
    "Return structured fields that match the requested output schema. "
    "If a field is genuinely missing from the document, use null."
)
# None lets the provider select its supported sampling default.
_DEFAULT_TEMPERATURE = None
_DEFAULT_MAX_TOKENS = 2048
_DEFAULT_MAX_RETRIES = 4
_DEFAULT_MAX_CONCURRENT = 4
_DEFAULT_BATCH_POLL_SECONDS = 30.0
_DEFAULT_BATCH_POLL_MAX_SECONDS = 300.0
_DEFAULT_BATCH_TIMEOUT_SECONDS = 86_400.0
_DEFAULT_BATCH_SIZE = 1000
_POLL_BACKOFF_FACTOR = 1.5
# Submitted-job records older than this are unrecoverable provider-side and
# only accumulate; prune on the next job write.
_STALE_JOB_DAYS = 30


class ResponseRejectedError(Exception):
    """A provider response failed the caller's validation (issue #849).

    Carries the billed usage so the batch budget still accounts for the call.
    The message is the validator's, which must not quote response values.
    """

    def __init__(self, message: str, failure: InferenceFailure) -> None:
        super().__init__(message)
        self.failure = failure


class BatchCancelledError(RuntimeError):
    """A native batch job hit batch_timeout_seconds and was cancelled.

    Message is artifact-safe: it names the timeout, never job contents.
    """


_DEFAULT_TIMEOUT_SECONDS = 60.0

# DuckDB cache writes can race when extraction is parallelized; serialize them.
_CACHE_WRITE_LOCK = threading.Lock()
_CACHE_LABEL = "LLM cache"

# API-level concurrency caps are account-wide, so gates live at module scope
# and are shared across every model in the process. One gate per configured
# size: models that agree on max_concurrent share a limit; models that
# disagree get independent gates (combined ceiling = sum of distinct sizes).
_GATES: dict[int, threading.BoundedSemaphore] = {}
_GATES_LOCK = threading.Lock()

type CredentialSelector = str | CredentialReference | None


def _fields_spec(options: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_fields = options.get("fields")
    if not isinstance(raw_fields, list) or not raw_fields:
        raise ValueError(
            "llm backend requires `options.fields: [{name, type, ...}]`"
        )
    fields: list[dict[str, Any]] = []
    for field in raw_fields:
        if not isinstance(field, dict) or any(
            not isinstance(key, str) for key in field
        ):
            raise ValueError(
                "llm backend requires `options.fields: [{name, type, ...}]`"
            )
        spec = {key: value for key, value in field.items() if isinstance(key, str)}
        if "values_from" in spec:
            raise ValueError(
                "llm field has an unresolved vocabulary; resolve the active warehouse "
                "before constructing a provider schema"
            )
        # `type: enum` is stel's declaration, not a JSON Schema type: normalize
        # it to the string it constrains, carrying the closed set as `enum` so
        # it reaches the provider schema on this path too (issue #304).
        if spec.pop("type", None) == "enum" or spec.get("values"):
            spec["type"] = "string"
            values = spec.pop("values", None)
            if values:
                spec["enum"] = list(values)
        elif "type" in field:
            spec["type"] = field["type"]
        fields.append(spec)
    return fields


def _protect_credential_selector(
    selector: CredentialSelector,
) -> tuple[CredentialReference | None, bool]:
    if selector is None or isinstance(selector, CredentialReference):
        return selector, True
    try:
        return CredentialReference.from_env_name(selector), True
    except CredentialReferenceError:
        return None, False


def _gate(size: int) -> threading.BoundedSemaphore:
    with _GATES_LOCK:
        if size not in _GATES:
            _GATES[size] = threading.BoundedSemaphore(size)
        return _GATES[size]


@register(
    options_model=LLMBackendOptions,
    native_batch=True,
    requires_credentials=True,
)
class LLMBackend(BaseBackend):
    """LLM-based extraction backend.

    Configures a schema in YAML, delegates structured output to a registered
    inference provider, and caches responses in DuckDB so re-runs are free.

    Options:
        provider:       Registered inference provider (default: anthropic)
        model:          Provider model id (default is owned by the provider)
        system_prompt:  Override system prompt
        cache_path:     Path to cache file (recommended: ./target/llm_cache.duckdb)
        fields:         [{name, type, description?}] — structured output schema
        temperature:    Sampling temperature (default provider-selected;
                        part of the cache key)
        max_tokens:     Response budget (default 2048); a truncated response is
                        an error, never partial data
        max_retries:    SDK retry budget for rate limits / transient errors
                        (default 4, exponential backoff)
        max_concurrent: Max in-flight API calls process-wide (default 4)
        api_key_env:    Operator-owned credential environment variable
        base_url:       Operator-owned custom provider endpoint
        timeout_seconds: Per-request timeout (default 60 seconds)
        batch:          Use the provider's native batch API (default false)
        batch_poll_seconds: Poll interval while a batch runs (default 30)
    """

    def name(self) -> str:
        return "llm"

    def supported_formats(self) -> list[str]:
        return [".txt", ".md"]

    def extract(self, path: Path, options: dict[str, Any]) -> ExtractionResult:
        return self.extract_with_budget(path, options, budget=None)

    def extract_with_budget(
        self,
        path: Path,
        options: dict[str, Any],
        *,
        budget: BudgetGuard | None,
        validate: FieldsValidator | None = None,
    ) -> ExtractionResult:
        options = self.parse_options(options)
        validate_llm_numeric_options(options)
        provider_name = str(options.get("provider", DEFAULT_LLM_PROVIDER))
        provider_options = options.get("provider_options") or None
        provider = (
            get_inference_provider(provider_name, profile_options=provider_options)
            if provider_options
            else get_inference_provider(provider_name)
        )
        model = resolve_provider_model(provider, options.get("model"))
        base_url = provider.resolve_base_url(options.get("base_url"))
        api_key_env = _provider_api_key_env(options, provider)
        _resolve_provider_credential(provider, api_key_env)
        fields_spec = _fields_spec(options)

        call_options: dict[str, Any] = {
            "provider": provider_name,
            "api_key_env": api_key_env,
        }
        if provider_options:
            call_options["provider_options"] = provider_options
        if base_url is not None:
            call_options["base_url"] = base_url
        if "timeout_seconds" in options:
            call_options["timeout_seconds"] = options["timeout_seconds"]

        fields, usage = extract_fields_with_usage(
            path.read_text(encoding="utf-8"),
            fields_spec=fields_spec,
            provider=provider_name,
            model=model,
            system=options.get("system_prompt", _DEFAULT_SYSTEM),
            cache_path=options.get("cache_path"),
            call_api=partial(self._call_api, **call_options),
            base_url=base_url,
            provider_options=provider_options,
            timeout_seconds=float(
                options.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)
            ),
            temperature=options.get("temperature", _DEFAULT_TEMPERATURE),
            max_tokens=int(options.get("max_tokens", _DEFAULT_MAX_TOKENS)),
            max_retries=int(options.get("max_retries", _DEFAULT_MAX_RETRIES)),
            max_concurrent=int(options.get("max_concurrent", _DEFAULT_MAX_CONCURRENT)),
            budget=budget,
            validate=validate,
        )
        return ExtractionResult(fields=fields, metrics=usage)

    def _call_api(
        self,
        content: str,
        model: str,
        system: str,
        fields_spec: list[dict[str, Any]],
        **kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]] | dict[str, Any]:
        return _default_call_api(content, model, system, fields_spec, **kwargs)

    def extract_batch(
        self, paths: list[Path], options: dict[str, Any]
    ) -> list[ExtractionResult | Exception]:
        return self.extract_batch_with_metrics(paths, options).items

    def extract_batch_with_metrics(
        self,
        paths: list[Path],
        options: dict[str, Any],
        *,
        budget: BudgetGuard | None = None,
        validate: FieldsValidator | None = None,
    ) -> BatchExtractionOutput:
        """Native batch extraction in deterministic bounded partitions.

        Cache hits resolve locally; uncached documents stream into
        partitions of min(batch_size, provider limit) and each partition is
        one resumable native batch submission (issue #149): the provider job
        id is persisted in the cache database before polling, so an
        interrupted run resumes the job instead of resubmitting it. Document
        text is held only for the partition in flight, bounding memory
        independently of corpus size. Budgets are checked before each
        submission and charged from each partition's results."""
        options = self.parse_options(options)
        validate_llm_numeric_options(options)
        provider_name = str(options.get("provider", DEFAULT_LLM_PROVIDER))
        provider_options = options.get("provider_options") or None
        provider = (
            get_inference_provider(provider_name, profile_options=provider_options)
            if provider_options
            else get_inference_provider(provider_name)
        )
        model = resolve_provider_model(provider, options.get("model"))
        base_url = provider.resolve_base_url(options.get("base_url"))
        api_key_env = _provider_api_key_env(options, provider)
        _resolve_provider_credential(provider, api_key_env)
        if not provider.supports_native_batch:
            raise RuntimeError(
                f"Inference provider '{provider_name}' does not support native "
                "batch execution; disable `batch:`."
            )
        fields_spec = _fields_spec(options)
        system = options.get("system_prompt", _DEFAULT_SYSTEM)
        fields_spec, system = _apply_enum_portability(provider, fields_spec, system)
        temperature = provider.resolve_temperature(options.get("temperature", _DEFAULT_TEMPERATURE))
        max_tokens = int(options.get("max_tokens", _DEFAULT_MAX_TOKENS))
        poll_seconds = float(
            options.get("batch_poll_seconds", _DEFAULT_BATCH_POLL_SECONDS)
        )
        poll_max_seconds = max(
            float(
                options.get(
                    "batch_poll_max_seconds", _DEFAULT_BATCH_POLL_MAX_SECONDS
                )
            ),
            poll_seconds,
        )
        timeout_seconds = float(
            options.get("batch_timeout_seconds", _DEFAULT_BATCH_TIMEOUT_SECONDS)
        )
        request_timeout_seconds = float(
            options.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)
        )
        partition_size = _effective_batch_size(
            provider, int(options.get("batch_size", _DEFAULT_BATCH_SIZE))
        )
        cache_path = options.get("cache_path")
        cache_path_obj = Path(cache_path) if cache_path is not None else None
        schema_hash = _hash_schema(system, fields_spec, temperature)
        provider_identity = provider.implementation_identity()
        options_fingerprint = profile_options_fingerprint(
            getattr(provider, "profile_options", None)
        )
        max_retries = int(options.get("max_retries", _DEFAULT_MAX_RETRIES))

        by_index: dict[int, ExtractionResult | Exception] = {}
        batch_metrics: dict[str, Any] = {
            "batch_submissions": 0,
            "batches_resumed": 0,
            "batches_completed": 0,
        }
        failed_totals: dict[str, int | float] = {}
        pending: list[tuple[int, str, str, str]] = []

        def _flush_partition() -> None:
            nonlocal pending
            if not pending:
                return
            requests = [
                BatchInferenceRequest(
                    f"req-{j}",
                    _inference_request(
                        content=text,
                        model=model,
                        system=system,
                        fields_spec=fields_spec,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ),
                )
                for j, (_, text, _, _) in enumerate(pending)
            ]
            job_key = _batch_job_key(
                provider=provider_name,
                provider_identity=provider_identity,
                model=model,
                schema_hash=schema_hash,
                max_tokens=max_tokens,
                cache_keys=[cache_key for *_rest, cache_key in pending],
            )
            admission = (
                budget.provider_calls(len(pending))
                if budget is not None
                else nullcontext(None)
            )
            with admission as reservation:
                batch_result, resumed = _run_message_batch(
                    requests,
                    provider=provider_name,
                    poll_seconds=poll_seconds,
                    api_key_env=api_key_env,
                    max_retries=max_retries,
                    poll_max_seconds=poll_max_seconds,
                    batch_timeout_seconds=timeout_seconds,
                    base_url=base_url,
                    request_timeout_seconds=request_timeout_seconds,
                    cache_path=cache_path_obj,
                    job_key=job_key,
                    provider_options=provider_options,
                )
                batch_metrics["batch_submissions"] += batch_result.batch_submissions
                batch_metrics["batches_resumed"] += 1 if resumed else 0
                batch_metrics["batches_completed"] += 1
                items = {item.request_id: item for item in batch_result.items}
                partition_metrics: list[Mapping[str, Any]] = []
                for j, (i, _, content_hash, cache_key) in enumerate(pending):
                    resolved = self._resolve_batch_item(
                        items.get(f"req-{j}"),
                        cache_path=cache_path_obj,
                        validate=validate,
                        cache_key=cache_key,
                        model=model,
                        content_hash=content_hash,
                        schema_hash=schema_hash,
                        provider_name=provider_name,
                        provider_identity=provider_identity,
                    )
                    if isinstance(resolved, ExtractionResult):
                        partition_metrics.append(resolved.metrics)
                    elif (
                        isinstance(resolved, ProviderError | ResponseRejectedError)
                        and resolved.failure is not None
                    ):
                        # Billed failures consume budget and are reported like
                        # billed successes (issue #71).
                        failure = resolved.failure
                        billed = {
                            "api_calls": failure.billed_requests,
                            **failure.usage.to_metrics(),
                        }
                        partition_metrics.append(billed)
                        for key, value in billed.items():
                            failed_totals[key] = failed_totals.get(key, 0) + value
                    by_index[i] = resolved
                if reservation is not None:
                    reservation.settle_many(partition_metrics)
            pending = []

        def _flush_and_record() -> None:
            _flush_partition()
            for key, value in failed_totals.items():
                batch_metrics[f"failed_{key}"] = value

        for i, path in enumerate(paths):
            try:
                if budget is not None:
                    budget.check_file_bytes(path.stat().st_size)
                text = path.read_text(encoding="utf-8")
            except BudgetExceededError:
                raise
            except Exception as e:
                by_index[i] = e
                continue
            content_hash = hashlib.blake2b(
                text.encode(), digest_size=HASH_DIGEST_SIZE
            ).hexdigest()
            cache_key = _cache_key(
                provider=provider_name,
                provider_identity=provider_identity,
                model=model,
                content_hash=content_hash,
                schema_hash=schema_hash,
                max_tokens=max_tokens,
                base_url=base_url,
                options_fingerprint=options_fingerprint,
            )
            cached = (
                _cache_get_valid(cache_path_obj, cache_key, validate)
                if cache_path_obj is not None
                else None
            )
            if cached is not None:
                by_index[i] = ExtractionResult(
                    fields=cached,
                    metrics={"api_calls": 0, "cache_hits": 1, **_ZERO_USAGE},
                )
                continue
            if budget is not None:
                budget.charge_bytes(path.stat().st_size)
            pending.append((i, text, content_hash, cache_key))
            if len(pending) >= partition_size:
                _flush_partition()
        _flush_and_record()

        return BatchExtractionOutput(
            [by_index[i] for i in range(len(paths))],
            metrics=batch_metrics,
        )

    @staticmethod
    def _resolve_batch_item(
        item: BatchInferenceItem | None,
        *,
        cache_path: Path | None,
        validate: FieldsValidator | None,
        cache_key: str,
        model: str,
        content_hash: str,
        schema_hash: str,
        provider_name: str,
        provider_identity: str,
    ) -> ExtractionResult | Exception:
        if item is None:
            return RuntimeError("Provider batch returned no result for document")
        if item.error is not None:
            # Providers may report billed usage on the item instead of
            # attaching an InferenceFailure themselves; synthesize the
            # envelope so budgets and failed_* metrics account for it.
            if item.usage is not None and item.error.failure is None:
                item.error.attach_failure(
                    InferenceFailure(
                        error_code="batch_item_failed",
                        usage=item.usage,
                        billed_requests=1,
                        provider=provider_name,
                        model=model,
                        implementation_identity=provider_identity,
                    )
                )
            return item.error
        if item.result is None:
            return RuntimeError("Provider batch returned an empty result")
        fields = dict(item.result.output)
        usage = item.result.usage.to_metrics()
        if validate is not None:
            # Before the cache write: a response the caller rejects must not be
            # stored, or every later run replays it (issue #849). The batch is
            # already billed, so the item fails with usage attached.
            try:
                validate(fields)
            except Exception as error:
                return ResponseRejectedError(
                    str(error),
                    InferenceFailure(
                        error_code="invalid_response",
                        usage=item.result.usage,
                        billed_requests=1,
                        provider=provider_name,
                        model=model,
                        implementation_identity=provider_identity,
                    ),
                )
        if cache_path is not None:
            _cache_put(
                cache_path,
                cache_key,
                model=model,
                content_hash=content_hash,
                schema_hash=schema_hash,
                fields=fields,
            )
        return ExtractionResult(
            fields=fields,
            metrics={"api_calls": 1, "cache_hits": 0, **_ZERO_USAGE, **usage},
        )


_ZERO_USAGE = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
}


def extract_fields_from_text(
    text: str,
    *,
    fields_spec: list[dict[str, Any]],
    provider: str = DEFAULT_LLM_PROVIDER,
    model: str | None = None,
    system: str = _DEFAULT_SYSTEM,
    cache_path: str | Path | None = None,
    call_api: Any = None,
    temperature: float | None = _DEFAULT_TEMPERATURE,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    max_concurrent: int = _DEFAULT_MAX_CONCURRENT,
    api_key_env: CredentialSelector = None,
    base_url: str | None = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Extract structured fields from text with a registered provider.

    Reusable from transform models that need to LLM-process rows of text
    (e.g. text extracted from PDFs in an upstream model). Discards usage;
    call `extract_fields_with_usage` to get token accounting too.

    `call_api` remains injectable for compatibility and deterministic tests.
    """
    api_key_env, credential_reference_is_valid = _protect_credential_selector(
        api_key_env
    )
    if not credential_reference_is_valid:
        raise ValueError(
            "llm api_key_env must be a valid environment-variable name"
        )
    fields, _ = extract_fields_with_usage(
        text,
        fields_spec=fields_spec,
        provider=provider,
        model=model,
        system=system,
        cache_path=cache_path,
        call_api=call_api,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=max_retries,
        max_concurrent=max_concurrent,
        api_key_env=api_key_env,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )
    return fields


def extract_fields_with_usage(
    text: str,
    *,
    fields_spec: list[dict[str, Any]],
    provider: str = DEFAULT_LLM_PROVIDER,
    model: str | None = None,
    system: str = _DEFAULT_SYSTEM,
    cache_path: str | Path | None = None,
    call_api: Any = None,
    temperature: float | None = _DEFAULT_TEMPERATURE,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    max_concurrent: int = _DEFAULT_MAX_CONCURRENT,
    api_key_env: CredentialSelector = None,
    base_url: str | None = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    provider_options: Mapping[str, Any] | None = None,
    output_cardinality: str = "one",
    budget: BudgetGuard | None = None,
    validate: FieldsValidator | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Like `extract_fields_from_text`, but also returns usage accounting
    (issue #75): api_calls, cache_hits, and token counts for the call. A cache
    hit is zero tokens and zero API calls — the cache stores only fields, and
    cached responses cost nothing.

    This is the shared structured-completion core (issue #144): both the
    document-oriented ``backend: llm`` extraction path (via
    :meth:`LLMBackend.extract_with_budget`) and native ``llm:`` map models (via
    :func:`stel.llm_map.execute_map_item`) route through it, so provider
    resolution, caching, retries, and usage accounting exist in one place.

    `output_cardinality` (issue #144) controls the requested output shape:
    ``one`` returns a single object; ``many`` returns ``{"items": [...]}`` for
    the caller to unwrap. The default preserves the single-object extraction
    contract and its cache keys unchanged.

    `validate` raises to reject a response (issue #849). It runs before the
    cache write, so a rejected response is never stored and replayed, and on a
    cache hit, where a failing entry (one an earlier release stored) is evicted
    and the provider is called again. Its message must not quote response
    values.

    When `budget` is present, a cache miss reserves the provider call before
    submitting it and settles measured usage before another response-capped
    call can be admitted. Cache hits return before admission and remain free.
    """
    api_key_env, credential_reference_is_valid = _protect_credential_selector(
        api_key_env
    )
    if not credential_reference_is_valid:
        raise ValueError(
            "llm api_key_env must be a valid environment-variable name"
        )
    validate_llm_numeric_options(
        {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_retries": max_retries,
            "max_concurrent": max_concurrent,
            "timeout_seconds": timeout_seconds,
        }
    )
    provider_instance = (
        get_inference_provider(provider, profile_options=provider_options)
        if provider_options
        else get_inference_provider(provider)
    )
    temperature = provider_instance.resolve_temperature(temperature)
    resolved_model = resolve_provider_model(provider_instance, model)
    resolved_base_url = provider_instance.resolve_base_url(base_url)
    fields_spec, system = _apply_enum_portability(
        provider_instance, fields_spec, system
    )
    content_hash = hashlib.blake2b(
        text.encode(), digest_size=HASH_DIGEST_SIZE
    ).hexdigest()
    schema_hash = _hash_schema(system, fields_spec, temperature, output_cardinality)
    cache_key = _cache_key(
        provider=provider,
        provider_identity=provider_instance.implementation_identity(),
        model=resolved_model,
        content_hash=content_hash,
        schema_hash=schema_hash,
        max_tokens=max_tokens,
        base_url=resolved_base_url,
        options_fingerprint=profile_options_fingerprint(
            getattr(provider_instance, "profile_options", None)
        ),
    )

    cache_path_obj = Path(cache_path) if cache_path is not None else None
    if cache_path_obj is not None:
        cached = _cache_get_valid(cache_path_obj, cache_key, validate)
        if cached is not None:
            return cached, {"api_calls": 0, "cache_hits": 1, **_ZERO_USAGE}

    fn = call_api
    if fn is None:
        fn = partial(
            _default_call_api,
            provider=provider,
            api_key_env=api_key_env,
            base_url=resolved_base_url,
            timeout_seconds=timeout_seconds,
            provider_options=provider_options,
            output_cardinality=output_cardinality,
        )
    admission = budget.provider_call() if budget is not None else nullcontext(None)
    with admission as reservation:
        try:
            with _gate(max_concurrent):
                raw = fn(
                    text,
                    resolved_model,
                    system,
                    fields_spec,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_retries=max_retries,
                )
        except ProviderError as error:
            if reservation is not None and error.failure is not None:
                reservation.settle(
                    error.failure.usage.to_metrics(),
                    actual_calls=error.failure.billed_requests,
                )
            raise

        # Injected test fakes may still return bare fields (the pre-#75 contract);
        # the real call returns (fields, usage).
        if isinstance(raw, tuple):
            result_fields, call_usage = raw
        else:
            result_fields, call_usage = raw, {}
        if not isinstance(result_fields, dict):
            raise ProviderResponseError(
                "provider structured output must be a mapping",
                safe_for_display=True,
            )
        normalized_usage = ProviderUsage.from_mapping(call_usage).to_metrics()
        usage = {
            "api_calls": 1,
            "cache_hits": 0,
            **_ZERO_USAGE,
            **normalized_usage,
        }
        if reservation is not None:
            reservation.settle(usage)

    if validate is not None:
        # After settling (the call is billed whatever the verdict) and before
        # the cache write, so a rejected response is never replayed.
        validate(result_fields)
    if cache_path_obj is not None:
        _cache_put(
            cache_path_obj,
            cache_key,
            model=resolved_model,
            content_hash=content_hash,
            schema_hash=schema_hash,
            fields=result_fields,
        )
    return result_fields, usage


def _default_call_api(
    content: str,
    model: str,
    system: str,
    fields_spec: list[dict[str, Any]],
    *,
    provider: str = DEFAULT_LLM_PROVIDER,
    temperature: float | None = _DEFAULT_TEMPERATURE,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    api_key_env: CredentialSelector = None,
    base_url: str | None = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    provider_options: Mapping[str, Any] | None = None,
    output_cardinality: str = "one",
) -> tuple[dict[str, Any], dict[str, Any]]:
    provider_instance = (
        get_inference_provider(provider, profile_options=provider_options)
        if provider_options
        else get_inference_provider(provider)
    )
    api_key_env, credential_reference_is_valid = _protect_credential_selector(
        api_key_env
    )
    if not credential_reference_is_valid:
        raise ProviderRequestError(
            provider,
            "credential resolution",
            code="invalid_credential_reference",
        )
    temperature = provider_instance.resolve_temperature(temperature)
    credential = _resolve_provider_credential(provider_instance, api_key_env)
    request = _inference_request(
        content=content,
        model=model,
        system=system,
        fields_spec=fields_spec,
        temperature=temperature,
        max_tokens=max_tokens,
        output_cardinality=output_cardinality,
    )
    failure: ProviderError | None = None
    result: InferenceResult | None = None
    try:
        result = provider_instance.validate_result(
            provider_instance.complete(
                request,
                credential=credential,
                runtime=ProviderRuntimeOptions(
                    max_retries=max_retries,
                    base_url=base_url,
                    timeout_seconds=timeout_seconds,
                ),
            )
        )
    except ProviderError as error:
        failure = sanitized_provider_error(
            provider, "inference", error
        )
    except Exception as error:
        if provider_error_debug_enabled() and log.isEnabledFor(logging.DEBUG):
            log.debug(
                "provider '%s' inference failed:\n%s",
                provider,
                redacted_exception_text(error),
                extra=PROVIDER_DIAGNOSTICS_EXTRA,
            )
        failure = provider_request_error(provider, "inference", error)
    if failure is not None:
        raise failure
    if result is None:
        raise AssertionError("provider inference did not produce a result")
    return dict(result.output), result.usage.to_metrics()


def _run_message_batch(
    requests: list[BatchInferenceRequest],
    *,
    provider: str = DEFAULT_LLM_PROVIDER,
    poll_seconds: float,
    api_key_env: CredentialSelector = None,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    poll_max_seconds: float = _DEFAULT_BATCH_POLL_MAX_SECONDS,
    batch_timeout_seconds: float = _DEFAULT_BATCH_TIMEOUT_SECONDS,
    base_url: str | None = None,
    request_timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    cache_path: Path | None = None,
    job_key: str | None = None,
    provider_options: Mapping[str, Any] | None = None,
) -> tuple[BatchInferenceResult, bool]:
    """Run one native batch partition: submit (or resume), poll with bounded
    backoff, fetch, and clear the persisted job record.

    The provider job id is persisted before the first poll, so a crash or
    interrupt leaves a record that the next run resumes instead of
    resubmitting — the submitted work is billed exactly once. On timeout the
    job is cancelled and the record removed. Returns the result plus whether
    an existing job was resumed."""
    provider_instance = (
        get_inference_provider(provider, profile_options=provider_options)
        if provider_options
        else get_inference_provider(provider)
    )
    api_key_env, credential_reference_is_valid = _protect_credential_selector(
        api_key_env
    )
    if not credential_reference_is_valid:
        raise ProviderRequestError(
            provider,
            "credential resolution",
            code="invalid_credential_reference",
        )
    credential = _resolve_provider_credential(provider_instance, api_key_env)
    runtime = ProviderRuntimeOptions(
        max_retries=max_retries,
        base_url=base_url,
        timeout_seconds=request_timeout_seconds,
    )
    resumed = False
    failure: Exception | None = None
    result: BatchInferenceResult | None = None
    try:
        batch_id = (
            _job_get(cache_path, job_key)
            if cache_path is not None and job_key is not None
            else None
        )
        if batch_id is not None:
            resumed = True
            log.info("resuming provider batch %s", batch_id)
        else:
            batch_id = validate_batch_job_id(
                provider_instance.submit_batch(
                    requests, credential=credential, runtime=runtime
                )
            )
            if cache_path is not None and job_key is not None:
                _job_put(cache_path, job_key, provider=provider, batch_id=batch_id)
        deadline = time.monotonic() + batch_timeout_seconds
        interval = poll_seconds
        while True:
            status = provider_instance.poll_batch(
                batch_id, credential=credential, runtime=runtime
            )
            if status.done:
                break
            now = time.monotonic()
            if now >= deadline:
                _cancel_batch_job(
                    provider_instance,
                    batch_id,
                    credential=credential,
                    runtime=runtime,
                )
                if cache_path is not None and job_key is not None:
                    _job_delete(cache_path, job_key)
                raise BatchCancelledError(
                    f"provider batch exceeded batch_timeout_seconds="
                    f"{batch_timeout_seconds:g} and was cancelled"
                )
            time.sleep(min(interval, max(deadline - now, 0.0)))
            interval = min(interval * _POLL_BACKOFF_FACTOR, poll_max_seconds)
        fetched = provider_instance.fetch_batch_results(
            batch_id, requests, credential=credential, runtime=runtime
        )
        validated = provider_instance.validate_batch_result(requests, fetched)
        if cache_path is not None and job_key is not None:
            _job_delete(cache_path, job_key)
        result = BatchInferenceResult(
            validated.items, batch_submissions=0 if resumed else 1
        )
    except BatchCancelledError:
        raise
    except ProviderError as error:
        failure = sanitized_provider_error(
            provider, "batch inference", error
        )
    except Exception as error:
        if provider_error_debug_enabled() and log.isEnabledFor(logging.DEBUG):
            log.debug(
                "provider '%s' batch inference failed:\n%s",
                provider,
                redacted_exception_text(error),
                extra=PROVIDER_DIAGNOSTICS_EXTRA,
            )
        failure = provider_request_error(provider, "batch inference", error)
    if failure is not None:
        raise failure
    if result is None:
        raise AssertionError("provider batch inference did not produce a result")
    return result, resumed


def _cancel_batch_job(
    provider_instance: InferenceProvider,
    batch_id: str,
    *,
    credential: Any,
    runtime: ProviderRuntimeOptions,
) -> None:
    """Best-effort cancel on timeout; the timeout error is raised regardless."""
    try:
        provider_instance.cancel_batch(
            batch_id, credential=credential, runtime=runtime
        )
    except Exception:
        log.debug("batch cancel failed for %s", batch_id)


def _effective_batch_size(provider: InferenceProvider, batch_size: int) -> int:
    limit = provider.max_batch_requests
    size = batch_size if limit is None else min(batch_size, limit)
    return max(size, 1)


def _batch_job_key(
    *,
    provider: str,
    provider_identity: str,
    model: str,
    schema_hash: str,
    max_tokens: int,
    cache_keys: list[str],
) -> str:
    """Deterministic identity of one submitted partition, built from hashes
    only — resumable without persisting any document content."""
    canonical = json.dumps(
        {
            "contract_version": PROVIDER_CONTRACT_VERSION,
            "provider": provider,
            "provider_identity": provider_identity,
            "model": model,
            "schema_hash": schema_hash,
            "max_tokens": max_tokens,
            "cache_keys": cache_keys,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.blake2b(
        canonical.encode(), digest_size=HASH_DIGEST_SIZE
    ).hexdigest()


def _inference_request(
    *,
    content: str,
    model: str,
    system: str,
    fields_spec: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int,
    output_cardinality: str = "one",
) -> InferenceRequest:
    if output_cardinality == "many":
        output_description = (
            "Return a list of objects under `items`, one per distinct result "
            "extracted from the input."
        )
    else:
        output_description = (
            "Return the extracted structured fields from the document."
        )
    return InferenceRequest(
        model=model,
        content=content,
        system_prompt=system,
        output_schema=_input_schema(fields_spec, output_cardinality),
        output_name="extract",
        output_description=output_description,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _resolve_provider_credential(
    provider: InferenceProvider,
    api_key_env: CredentialSelector,
) -> ProviderCredential | None:
    api_key_env, credential_reference_is_valid = _protect_credential_selector(
        api_key_env
    )
    failure: ProviderError | None = None
    credential: ProviderCredential | None = None
    if not credential_reference_is_valid:
        failure = ProviderRequestError(
            provider.name(),
            "credential resolution",
            code="invalid_credential_reference",
        )
    try:
        if failure is None:
            credential = provider.resolve_credential(api_key_env)
    except ProviderError as error:
        failure = sanitized_provider_error(
            provider.name(), "credential resolution", error
        )
    except Exception as error:
        failure = ProviderRequestError(
            provider.name(),
            "credential resolution",
            code=type(error).__name__,
        )
    if failure is not None:
        raise failure
    return credential


def _api_key_env(
    options: dict[str, Any],
) -> tuple[CredentialReference | None, bool]:
    value = options.get("api_key_env")
    if not isinstance(value, str | CredentialReference | None):
        return None, False
    return _protect_credential_selector(value)


def _provider_api_key_env(
    options: dict[str, Any], provider: InferenceProvider
) -> CredentialReference | None:
    configured, credential_reference_is_valid = _api_key_env(options)
    if not credential_reference_is_valid:
        options = {}
        raise ValueError(
            "llm api_key_env must be a valid environment-variable name"
        )
    if configured is not None:
        return configured
    default = provider.default_credential_env
    if default is None:
        return None
    return CredentialReference.from_env_name(default)


def _input_schema(
    fields_spec: list[dict[str, Any]],
    output_cardinality: str = "one",
) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    for f in fields_spec:
        name = f["name"]
        ftype = f.get("type", "string")
        prop: dict[str, Any] = {"type": ftype}
        if "description" in f:
            prop["description"] = f["description"]
        if ftype == "array":
            prop["items"] = f.get("items", {"type": "string"})
        if f.get("enum"):
            # Constrains the field at the API boundary rather than asking the
            # model politely for one of the labels (issue #304).
            prop["enum"] = list(f["enum"])
        properties[name] = prop
    object_schema = {"type": "object", "properties": properties}
    if output_cardinality == "many":
        # Fan-out models ask the provider for a list of objects; the caller
        # unwraps `items`. `one` keeps the flat object schema unchanged.
        return {
            "type": "object",
            "properties": {"items": {"type": "array", "items": object_schema}},
            "required": ["items"],
        }
    return object_schema


def _apply_enum_portability(
    provider: Any, fields_spec: list[dict[str, Any]], system: str
) -> tuple[list[dict[str, Any]], str]:
    """Move enum constraints into the prompt for providers whose schema can't carry them.

    The declared value set is enforced as far as the provider allows and
    communicated regardless (issue #304). Where the structured-output surface
    accepts an `enum`, that is the constraint and the prompt says nothing extra
    — asking politely on top of a hard constraint only spends tokens. Where it
    cannot, the key is stripped rather than sent to be ignored or rejected, and
    the labels are rendered into the system prompt instead.

    Applied before the schema hash is taken, so the two paths cache separately:
    they are genuinely different requests.
    """
    if provider.supports_schema_enum:
        return fields_spec, system
    constrained = [spec for spec in fields_spec if spec.get("enum")]
    if not constrained:
        return fields_spec, system
    stripped = [
        {
            key: value
            for key, value in spec.items()
            if key not in ("enum", "enum_descriptions")
        }
        for spec in fields_spec
    ]
    lines = "\n".join(_enum_portability_line(spec) for spec in constrained)
    return stripped, f"{system}\n\nAllowed values:\n{lines}"


def _enum_portability_line(spec: dict[str, Any]) -> str:
    # A vocabulary term's `description:` (issue #625) renders as its own
    # line so a provider without schema enums still sees what a label means,
    # not only its name. A field with no described values keeps the original
    # one-line form unchanged.
    descriptions: dict[str, str] = spec.get("enum_descriptions") or {}
    if not descriptions:
        return f"- {spec['name']}: use exactly one of " + ", ".join(
            str(value) for value in spec["enum"]
        )
    value_lines = "\n".join(
        f"  - {value}: {descriptions[value]}" if value in descriptions else f"  - {value}"
        for value in spec["enum"]
    )
    return f"- {spec['name']}: use exactly one of\n{value_lines}"


def _hash_schema(
    system: str,
    fields_spec: list[dict[str, Any]],
    temperature: float | None,
    output_cardinality: str = "one",
) -> str:
    payload: dict[str, Any] = {
        "system": system,
        "fields": fields_spec,
        "temperature": temperature,
    }
    # Preserve existing cache keys for the default (single-object) path; only
    # fan-out requests fold the cardinality into the schema hash.
    if output_cardinality != "one":
        payload["output_cardinality"] = output_cardinality
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.blake2b(
        canonical.encode(), digest_size=HASH_DIGEST_SIZE
    ).hexdigest()


def _cache_key(
    *,
    provider: str,
    provider_identity: str,
    model: str,
    content_hash: str,
    schema_hash: str,
    max_tokens: int,
    base_url: str | None = None,
    options_fingerprint: str | None = None,
) -> str:
    # Keyed on the semantic request plus the provider's contract identity —
    # not the backend implementation or stel release, so cached responses
    # survive routine upgrades. Row-shaping changes invalidate incremental
    # state through the model code version instead.
    payload = {
        "contract_version": PROVIDER_CONTRACT_VERSION,
        "provider": provider,
        "provider_identity": provider_identity,
        "model": model,
        "content_hash": content_hash,
        "schema_hash": schema_hash,
        "max_tokens": max_tokens,
    }
    if base_url is not None:
        payload["base_url"] = base_url
    if options_fingerprint is not None:
        # Semantic provider_options change what the provider returns, so
        # they isolate cache entries; execution/credential fields never
        # reach this fingerprint.
        payload["provider_options"] = options_fingerprint
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.blake2b(
        canonical.encode(), digest_size=HASH_DIGEST_SIZE
    ).hexdigest()
    return f"provider-v{PROVIDER_CONTRACT_VERSION}|{provider}|{model}|{digest}"


_JOB_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS llm_batch_jobs (
    job_key VARCHAR PRIMARY KEY,
    provider VARCHAR NOT NULL,
    batch_id VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL
)
"""


def _job_get(path: Path, job_key: str) -> str | None:
    """Provider batch id persisted for this partition identity, if any.

    Rows hold only the job-key hash, provider name, provider job id, and a
    timestamp — no document content, prompt, credential, or response data.
    """
    if os.name == "nt":
        if not path.exists():
            return None
    elif not harden_cache_files(path, require_main=True, label=_CACHE_LABEL):
        return None
    con = duckdb.connect(str(path), read_only=True)
    try:
        row = con.execute(
            "SELECT batch_id FROM llm_batch_jobs WHERE job_key = ?", [job_key]
        ).fetchone()
    except duckdb.CatalogException:
        return None
    finally:
        con.close()
    if row is None:
        return None
    try:
        return validate_batch_job_id(row[0])
    except ProviderBatchError:
        return None


def _job_put(path: Path, job_key: str, *, provider: str, batch_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_WRITE_LOCK:
        if os.name != "nt":
            harden_cache_files(path, require_main=False, label=_CACHE_LABEL)
        with private_cache_umask():
            con = duckdb.connect(str(path))
            try:
                con.execute(_JOB_TABLE_DDL)
                con.execute(
                    "DELETE FROM llm_batch_jobs WHERE created_at < "
                    f"current_timestamp - INTERVAL {_STALE_JOB_DAYS} DAY"
                )
                con.execute(
                    """
                    INSERT INTO llm_batch_jobs
                        (job_key, provider, batch_id, created_at)
                    VALUES (?, ?, ?, current_timestamp)
                    ON CONFLICT (job_key) DO UPDATE SET
                        provider   = excluded.provider,
                        batch_id   = excluded.batch_id,
                        created_at = excluded.created_at
                    """,
                    [job_key, provider, batch_id],
                )
            finally:
                con.close()
        if os.name != "nt":
            harden_cache_files(path, require_main=True, label=_CACHE_LABEL)


def _job_delete(path: Path, job_key: str) -> None:
    if not path.exists():
        return
    with _CACHE_WRITE_LOCK:
        con = duckdb.connect(str(path))
        try:
            con.execute(
                "DELETE FROM llm_batch_jobs WHERE job_key = ?", [job_key]
            )
        except duckdb.CatalogException:
            pass
        finally:
            con.close()


def _cache_get(path: Path, key: str) -> dict[str, Any] | None:
    if os.name == "nt":
        if not path.exists():
            return None
    elif not harden_cache_files(path, require_main=True, label=_CACHE_LABEL):
        return None
    con = duckdb.connect(str(path), read_only=True)
    try:
        row = con.execute(
            "SELECT response_json FROM llm_cache WHERE cache_key = ?", [key]
        ).fetchone()
    except duckdb.CatalogException:
        return None
    finally:
        con.close()
    return json.loads(row[0]) if row else None


def _cache_get_valid(
    path: Path, key: str, validate: FieldsValidator | None
) -> dict[str, Any] | None:
    """A cached response, or None when absent or rejected by ``validate``.

    A rejected entry is evicted: it would otherwise be replayed, identically
    rejected, on every run until the cache file is deleted (issue #849).
    """
    cached = _cache_get(path, key)
    if cached is None or validate is None:
        return cached
    try:
        validate(cached)
    except Exception:
        _cache_delete(path, key)
        return None
    return cached


def _cache_delete(path: Path, key: str) -> None:
    if not path.exists():
        return
    with _CACHE_WRITE_LOCK:
        con = duckdb.connect(str(path))
        try:
            con.execute("DELETE FROM llm_cache WHERE cache_key = ?", [key])
        except duckdb.CatalogException:
            pass
        finally:
            con.close()


def _cache_put(
    path: Path,
    key: str,
    *,
    model: str,
    content_hash: str,
    schema_hash: str,
    fields: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_WRITE_LOCK:
        _cache_put_locked(path, key, model, content_hash, schema_hash, fields)


def _cache_put_locked(
    path: Path,
    key: str,
    model: str,
    content_hash: str,
    schema_hash: str,
    fields: dict[str, Any],
) -> None:
    if os.name != "nt":
        harden_cache_files(path, require_main=False, label=_CACHE_LABEL)
    with private_cache_umask():
        con = duckdb.connect(str(path))
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key VARCHAR PRIMARY KEY,
                    model VARCHAR NOT NULL,
                    content_hash VARCHAR NOT NULL,
                    schema_hash VARCHAR NOT NULL,
                    response_json VARCHAR NOT NULL,
                    created_at TIMESTAMP NOT NULL
                )
                """
            )
            con.execute(
                """
                INSERT INTO llm_cache
                    (cache_key, model, content_hash, schema_hash, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, current_timestamp)
                ON CONFLICT (cache_key) DO UPDATE SET
                    response_json = excluded.response_json,
                    created_at    = excluded.created_at
                """,
                [key, model, content_hash, schema_hash, json.dumps(fields)],
            )
        finally:
            con.close()
    if os.name != "nt":
        harden_cache_files(path, require_main=True, label=_CACHE_LABEL)
