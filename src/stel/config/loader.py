from __future__ import annotations

import hashlib
import itertools
import os
import re
import stat
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .identifiers import (
    LEGACY_DUCKDB_FILENAME,
    LEGACY_PROJECT_FILENAME,
    PROJECT_FILENAME,
)
from .model import FieldConfig, ModelConfig, ModelKind, protect_model_llm_credential_option
from .project import ProjectConfig
from .source import SourceConfig, SourceFile
from .vocabulary import VALUES_FROM_PATTERN, Vocabulary
from .yaml_diagnostics import (
    YAML_LOAD_FAILURES,
    ConfigPath,
    YamlDocument,
    YamlProvenance,
    format_yaml_load_failure,
    format_yaml_parse_error,
    parse_yaml_document,
)


class ConfigError(Exception):
    pass


_MAX_FOR_EACH_VARIANTS = 256
_MAX_SLUG_LEN = 32
_MATRIX_RE = re.compile(r"\$\{matrix\.([A-Za-z_][A-Za-z0-9_]*)\}")


def _value_slug(value: Any) -> str:
    if isinstance(value, list):
        return "_".join(_value_slug(v) for v in value) or "empty"
    raw = str(value).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    if not slug:
        slug = "x"
    if len(slug) > _MAX_SLUG_LEN:
        h = hashlib.sha256(slug.encode()).hexdigest()[:8]
        slug = slug[: _MAX_SLUG_LEN - 9] + "_" + h
    return slug


def _variant_name(base: str, axis_names: list[str], combo: tuple[Any, ...]) -> str:
    parts = [base]
    for key, value in zip(axis_names, combo, strict=True):
        parts.append(f"{key}_{_value_slug(value)}")
    return "__".join(parts)


def _substitute(value: Any, matrix: dict[str, Any]) -> Any:
    if isinstance(value, str):
        m = _MATRIX_RE.fullmatch(value)
        if m:
            key = m.group(1)
            if key not in matrix:
                raise ConfigError(
                    f"Matrix placeholder '${{matrix.{key}}}' references unknown axis '{key}'"
                )
            return matrix[key]

        def _repl(mo: re.Match[str]) -> str:
            k = mo.group(1)
            if k not in matrix:
                raise ConfigError(
                    f"Matrix placeholder '${{matrix.{k}}}' references unknown axis '{k}'"
                )
            return str(matrix[k])

        return _MATRIX_RE.sub(_repl, value)
    if isinstance(value, dict):
        return {k: _substitute(v, matrix) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, matrix) for v in value]
    return value


def _expand_for_each(models: list[ModelConfig]) -> list[ModelConfig]:
    """Expand for_each template ModelConfigs into concrete variants.

    Used for programmatic/test construction where models are already validated.
    The load-time path uses _expand_single_raw_model instead, which expands
    before strict Pydantic validation so typed fields can hold placeholders.
    """
    result: list[ModelConfig] = []
    for model in models:
        if model.for_each is None:
            result.append(model)
            continue

        axes = model.for_each
        axis_names = list(axes.keys())

        # P2: check size before materialising all combinations.
        total = 1
        for vals in axes.values():
            total *= len(vals)
        if total > _MAX_FOR_EACH_VARIANTS:
            raise ConfigError(
                f"Model '{model.name}': for_each expands to {total} variants "
                f"(max {_MAX_FOR_EACH_VARIANTS})"
            )

        base_name = model.name
        base_dict = model.model_dump(mode="python", exclude={"for_each"})
        seen_names: set[str] = set()

        for combo in itertools.product(*[axes[k] for k in axis_names]):
            matrix = dict(zip(axis_names, combo, strict=True))
            variant_name = _variant_name(base_name, axis_names, combo)

            if variant_name in seen_names:
                raise ConfigError(
                    f"Model '{base_name}': variant name collision '{variant_name}'; "
                    "two axis value combinations produce the same slug"
                )
            seen_names.add(variant_name)

            variant_dict: dict[str, Any] = _substitute(base_dict, matrix)
            variant_dict["name"] = variant_name

            tags: list[str] = list(variant_dict.get("tags") or [])
            if base_name not in tags:
                tags.append(base_name)
            variant_dict["tags"] = tags

            try:
                variant = ModelConfig.model_validate(variant_dict)
            except ValidationError as e:
                raise ConfigError(
                    f"Model '{base_name}' for_each variant '{variant_name}' failed validation:\n"
                    f"{e}"
                ) from e

            variant._yaml_provenance = model._yaml_provenance
            result.append(variant)

    return result


# ---------------------------------------------------------------------------
# Raw-dict model loading — for_each expansion before strict validation
# ---------------------------------------------------------------------------


class _RawModelFile(BaseModel):
    """Parses the file-level YAML structure without validating individual models.
    Models are kept as raw dicts so for_each expansion can happen before
    strict per-field Pydantic validation."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[2] = 2
    models: list[dict[str, Any]] = Field(default_factory=list)


_AXIS_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _expand_single_raw_model(
    raw_dict: dict[str, Any],
    index: int,
    path: Path,
    document: YamlDocument,
) -> list[ModelConfig]:
    """Validate one raw model dict from a YAML file, expanding for_each first.

    For templates the raw dict is never validated as ModelConfig directly —
    substitution runs first, then each expanded variant is validated.  This
    lets typed fields (chunk_size, dimensions, materialization, …) carry
    ${matrix.KEY} placeholder strings in the template YAML.
    """
    for_each = raw_dict.get("for_each")
    model_prefix: ConfigPath = ("models", index)

    if for_each is None:
        config_error: ConfigError | None = None
        try:
            model = ModelConfig.model_validate(raw_dict)
        except ValidationError as e:
            diag = document.format_validation_errors(path, e, prefix=model_prefix)
            config_error = ConfigError(f"Invalid YAML at {path}:\n{diag}")
        if config_error is not None:
            raw_dict = {}  # drop sensitive input before raising
            raise config_error
        _assert_has_kind(model, path, document, model_prefix)
        model._yaml_provenance = YamlProvenance(
            file_path=path,
            config_path=model_prefix,
            _document=document,
        )
        return [model]

    # --- Template with for_each ---
    name: str = raw_dict.get("name") or "<unknown>"

    if not isinstance(for_each, dict) or not for_each:
        raise ConfigError(
            document.format_message(
                path, (*model_prefix, "for_each"), "for_each must be a non-empty mapping"
            )
        )

    for axis_name, values in for_each.items():
        if not _AXIS_IDENT_RE.fullmatch(str(axis_name)):
            raise ConfigError(
                document.format_message(
                    path,
                    (*model_prefix, "for_each"),
                    f"axis name '{axis_name}' must be a valid identifier "
                    "(letters, digits, underscores; start with letter or _)",
                )
            )
        if not isinstance(values, list) or not values:
            raise ConfigError(
                document.format_message(
                    path,
                    (*model_prefix, "for_each", axis_name),
                    f"axis '{axis_name}' must be a non-empty list",
                )
            )

    axis_names: list[str] = [str(k) for k in for_each]
    total = 1
    for vals in for_each.values():
        total *= len(vals)
    if total > _MAX_FOR_EACH_VARIANTS:
        raise ConfigError(
            document.format_message(
                path,
                (*model_prefix, "for_each"),
                f"model '{name}' for_each expands to {total} variants "
                f"(max {_MAX_FOR_EACH_VARIANTS})",
            )
        )

    base_dict = {k: v for k, v in raw_dict.items() if k != "for_each"}
    seen_names: set[str] = set()
    result: list[ModelConfig] = []

    for combo in itertools.product(*[for_each[k] for k in axis_names]):
        matrix: dict[str, Any] = dict(zip(axis_names, combo, strict=True))
        variant_name = _variant_name(name, axis_names, combo)

        if variant_name in seen_names:
            raise ConfigError(
                f"Model '{name}': variant name collision '{variant_name}'; "
                "two axis value combinations produce the same slug"
            )
        seen_names.add(variant_name)

        variant_dict: dict[str, Any] = _substitute(base_dict, matrix)
        variant_dict["name"] = variant_name

        tags: list[str] = list(variant_dict.get("tags") or [])
        if name not in tags:
            tags.append(name)
        variant_dict["tags"] = tags

        try:
            variant = ModelConfig.model_validate(variant_dict)
        except ValidationError as e:
            raise ConfigError(
                f"Model '{name}' for_each variant '{variant_name}' failed validation:\n{e}"
            ) from e

        _assert_has_kind(variant, path, document, model_prefix)
        variant._yaml_provenance = YamlProvenance(
            file_path=path,
            config_path=model_prefix,
            _document=document,
        )
        result.append(variant)

    return result


def _assert_has_kind(
    model: ModelConfig,
    path: Path,
    document: YamlDocument,
    config_path: ConfigPath,
) -> None:
    if model.kind_block_count == 0:
        raise ConfigError(
            document.format_message(
                path,
                config_path,
                f"Model '{model.name}' is missing a kind block "
                f"({'/'.join(ModelKind)})",
            )
        )


def _load_model_yaml_dir(
    directory: Path,
    *,
    postprocess: Callable[[ModelConfig], None] | None = None,
) -> list[ModelConfig]:
    """Walk a model directory, expanding for_each templates before validation.

    Mirrors the walk logic of _load_yaml_dir but uses _RawModelFile + raw-dict
    expansion so typed fields in for_each templates can hold placeholder strings.
    """
    description = "Model configuration"

    if not directory.exists():
        return []
    if directory.is_symlink():
        raise ConfigError(
            f"Refusing to traverse symlinked {description.lower()} directory: "
            f"{directory}"
        )
    if not directory.is_dir():
        raise ConfigError(f"{description} root is not a directory: {directory}")

    def _walk_error(error: OSError) -> None:
        err_path = error.filename or str(directory)
        raise ConfigError(
            f"Could not traverse {description.lower()} directory {err_path}: {error}"
        ) from error

    out: list[ModelConfig] = []
    for root, dirnames, filenames in os.walk(
        directory,
        topdown=True,
        onerror=_walk_error,
        followlinks=False,
    ):
        root_path = Path(root)
        dirnames.sort()
        filenames.sort()
        for dirname in dirnames:
            candidate = root_path / dirname
            if candidate.is_symlink():
                raise ConfigError(
                    f"Refusing to traverse symlinked {description.lower()} "
                    f"directory: {candidate}"
                )
        for filename in filenames:
            if not filename.endswith(".yml"):
                continue
            file_path = root_path / filename
            _validate_config_file(
                file_path,
                allowed_root=directory,
                description=description,
            )
            raw_file, document = _parse_yaml_with_document(file_path, _RawModelFile)
            for index, raw_model in enumerate(raw_file.models):
                for model in _expand_single_raw_model(raw_model, index, file_path, document):
                    if postprocess is not None:
                        postprocess(model)
                    out.append(model)

    return out


def _guard_legacy_inline_duckdb(project: ProjectConfig, project_dir: Path) -> None:
    """Refuse to open an empty default database next to the pre-#313 one.

    The zero-config path's default file moved with the rename. Connecting to
    the new name would create it, find no state, and reprocess every model's
    corpus at provider cost - silently, because an absent DuckDB file is
    indistinguishable from a first run. Only fires when the operator never
    wrote `path:`; whoever named their database chose it.
    """
    if "path" in project.duckdb.model_fields_set:
        return
    default_path = project_dir / project.duckdb.path
    if default_path.exists():
        return
    legacy_path = default_path.with_name(LEGACY_DUCKDB_FILENAME)
    if not legacy_path.exists():
        return
    raise ConfigError(
        f"The default inline DuckDB database is now "
        f"`{project.duckdb.path.as_posix()}`, but this project's data is in "
        f"`{legacy_path.relative_to(project_dir).as_posix()}` - the name stel "
        f"used before it was renamed (#313). Opening the new default would "
        f"create an empty database and reprocess every model at provider cost."
        f"""

Point the project at the existing database:

    duckdb:
      path: {legacy_path.relative_to(project_dir).as_posix()}

Then run `stel migrate` to bring its internal table names up to date.
Or delete the old file if starting fresh is what you want."""
    )


def _raise_for_missing_project_file(project_dir: Path, project_path: Path) -> None:
    """Explain a missing project file, naming the pre-rename one if it is there.

    This is the first error an upgrading project hits, before any of the
    warehouse-name guards can run, so it is worth as much as they get. The
    legacy file is only ever *reported* — never loaded (issue #324).
    """
    legacy_path = project_dir / LEGACY_PROJECT_FILENAME
    if legacy_path.exists() or legacy_path.is_symlink():
        raise ConfigError(
            f"No {PROJECT_FILENAME} found at {project_path}, but "
            f"{LEGACY_PROJECT_FILENAME} is right beside it - the name stel "
            f"used before it was renamed (#313)."
            f"""

Rename it:

    git mv {LEGACY_PROJECT_FILENAME} {PROJECT_FILENAME}

Then run `stel migrate` to bring the warehouse's internal table names up to
date."""
        )
    raise ConfigError(f"No {PROJECT_FILENAME} found at {project_path}")


def load_project_file(project_dir: Path) -> ProjectConfig:
    """`stel_project.yml` alone, for a caller that needs a layout path even when
    a source or model file is broken."""
    project_path = project_dir / PROJECT_FILENAME
    if not project_path.exists() and not project_path.is_symlink():
        _raise_for_missing_project_file(project_dir, project_path)
    _validate_config_file(
        project_path,
        allowed_root=project_dir,
        description="Project configuration",
    )

    project, project_document = _parse_yaml_with_document(
        project_path,
        ProjectConfig,
    )
    project._yaml_provenance = YamlProvenance(
        file_path=project_path,
        config_path=(),
        _document=project_document,
    )
    return project


def load_project(
    project_dir: Path,
) -> tuple[ProjectConfig, list[SourceConfig], list[ModelConfig]]:
    project = load_project_file(project_dir)

    # Local import: paths.py imports ConfigError from this module.
    from ..paths import resolve_within_project

    # Layout paths always stay inside the project — there is no sane reason
    # for models/ or target/ to live outside the repo, and no opt-in (#65).
    layout: list[tuple[str, Path]] = [
        *(("source-paths", p) for p in project.source_paths),
        *(("model-paths", p) for p in project.model_paths),
        *(("transform-paths", p) for p in project.transform_paths),
        ("target-path", project.target_path),
    ]
    for label, layout_path in layout:
        resolve_within_project(layout_path, project_dir, surface=f"`{label}`")
    if project.profile is None:
        resolve_within_project(
            project.duckdb.path,
            project_dir,
            surface="Inline `duckdb.path`",
            hint="Declare a profile and put external warehouse paths in profiles.yml.",
        )
        _guard_legacy_inline_duckdb(project, project_dir)

    sources: list[SourceConfig] = []
    for source_dir in project.source_paths:
        configured = project_dir / source_dir
        resolved = resolve_within_project(
            source_dir, project_dir, surface="`source-paths`"
        )
        _reject_symlink_directory_components(
            configured, project_dir, description="Source configuration root"
        )
        sources.extend(
            _load_yaml_dir(
                resolved,
                SourceFile,
                lambda f: f.sources,
                description="Source configuration",
            )
        )

    models: list[ModelConfig] = []
    default_backend = project.extraction.default_backend

    def protect_loaded_model(model: ModelConfig) -> None:
        extraction = model.extraction
        if extraction is not None and (extraction.backend or default_backend) == "llm":
            protect_model_llm_credential_option(model)

    for model_dir in project.model_paths:
        configured = project_dir / model_dir
        resolved = resolve_within_project(
            model_dir, project_dir, surface="`model-paths`"
        )
        _reject_symlink_directory_components(
            configured, project_dir, description="Model configuration root"
        )
        models.extend(
            _load_model_yaml_dir(
                resolved,
                postprocess=protect_loaded_model,
            )
        )

    # for_each expansion is inline in _load_model_yaml_dir, so models here
    # are already fully expanded.  _populate_sql_depends_on therefore runs on
    # the concrete variants, which is correct when transform.path itself
    # contains a ${matrix.KEY} placeholder.
    _populate_sql_depends_on(models, project_dir)
    # Local imports: both modules use ConfigError and file validation. The
    # ontology import goes first: a CSV vocabulary's term may name a class it
    # declares, and it validates the merged declaration as a whole.
    from ..ontology_import import resolve_ontologies
    from ..vocabulary_sources import resolve_csv_vocabularies

    resolve_ontologies(project, project_dir)
    resolve_csv_vocabularies(project, project_dir)
    _resolve_declared_vocabularies(project, models)

    return project, sources, models


def _resolve_declared_vocabularies(project: ProjectConfig, models: list[ModelConfig]) -> None:
    """Replace every `values_from: vocab.<name>` with its vocabulary's labels.

    Inline and CSV vocabularies resolve before `load_project` returns, so
    consumers see an ordinary `values:` list (issue #625). Warehouse-backed
    references remain explicit until runtime preflight resolves their snapshot
    and calls this function again (#718). An unknown vocabulary name fails here: before source
    discovery, credentials, or any provider call, which matches every other
    structural check in this function.

    Covers both of stel's independent enum-declaration surfaces: a model's
    top-level `fields:` (`FieldConfig`), and a `backend: llm` extraction
    model's `extraction.options.fields` — still the raw dict the YAML
    produced at this point, not yet a typed `LLMFieldSpec` — which separately
    drives that backend's provider schema and prompt. Resolving both here, in
    one pass, is what lets one declaration back both surfaces; resolving only
    the first would leave a `backend: llm` model's actual provider request
    unconstrained even though its warehouse-side `accepted_values` check
    looked declared (#639 review).
    """
    for model in models:
        if any(field.values_from for field in model.fields):
            model.fields = [
                _resolve_field_values_from(project, model, field)
                for field in model.fields
            ]
        if model.extraction is not None:
            _resolve_extraction_options_values_from(project, model)


def _resolve_field_values_from(
    project: ProjectConfig, model: ModelConfig, field: FieldConfig
) -> FieldConfig:
    if field.values_from is None:
        return field
    vocabulary = _vocabulary_for(project, model.name, field.name, field.values_from)
    if vocabulary.source is not None:
        return field
    return field.model_copy(
        update={
            "values": vocabulary.labels(),
            "values_from": None,
            "value_descriptions": vocabulary.descriptions(),
        }
    )


def _resolve_extraction_options_values_from(project: ProjectConfig, model: ModelConfig) -> None:
    assert model.extraction is not None
    raw_fields = model.extraction.options.get("fields")
    if not isinstance(raw_fields, list):
        return
    for entry in raw_fields:
        if not isinstance(entry, dict) or "values_from" not in entry:
            continue
        values_from = entry["values_from"]
        field_name = entry.get("name", "<unnamed>")
        if not isinstance(values_from, str):
            raise ConfigError(
                project.format_yaml_diagnostic(
                    f"Model '{model.name}' extraction option field "
                    f"'{field_name}' declares `values_from:` that is not a string"
                )
            )
        vocabulary = _vocabulary_for(project, model.name, field_name, values_from)
        if entry.get("values"):
            raise ConfigError(
                f"Model '{model.name}' field '{field_name}' declares both "
                "`values:` and `values_from:`"
            )
        field_type = next(
            (entry[key] for key in ("type", "data_type", "data-type", "dtype") if key in entry),
            "string",
        )
        if field_type != "enum":
            raise ConfigError(
                f"Model '{model.name}' field '{field_name}' uses `values_from:`; use `type: enum`"
            )
        if vocabulary.source is not None:
            continue
        # `LLMFieldSpec` (backends/options.py) has no `values_from` field and
        # forbids unknown keys, so this must be fully resolved to a plain
        # `values:` list before that validation ever sees it — the same
        # requirement `FieldConfig` satisfies structurally, enforced here by
        # hand since this is still an untyped dict. Term descriptions are not
        # carried onto this path: `LLMFieldSpec` would need its own field to
        # receive them, which is a bounded, separately-tracked follow-up.
        del entry["values_from"]
        entry["values"] = vocabulary.labels()


def _vocabulary_for(
    project: ProjectConfig, model_name: str, field_name: str, values_from: str
) -> Vocabulary:
    match = VALUES_FROM_PATTERN.match(values_from)
    if match is None:
        raise ConfigError(
            project.format_yaml_diagnostic(
                f"Model '{model_name}' field '{field_name}' declares "
                f"`values_from: {values_from}`, which must look like 'vocab.<name>'"
            )
        )
    vocab_name = match.group(1)
    vocabulary = project.vocabularies.get(vocab_name)
    if vocabulary is None:
        raise ConfigError(
            project.format_yaml_diagnostic(
                f"Model '{model_name}' field '{field_name}' declares "
                f"`values_from: vocab.{vocab_name}`, which is not declared under "
                f"`vocabularies:` in {PROJECT_FILENAME}. Available: "
                f"{sorted(project.vocabularies) or '(none declared)'}"
            )
        )
    return vocabulary


def _populate_sql_depends_on(
    models: list[ModelConfig], project_dir: Path
) -> None:
    """Derive `depends_on` for SQL transforms from their `.sql` ref()s at load
    time, so every DAG consumer — the compiler, manifest, run_results, and the
    runner — sees the same lineage edges. Only fills an unset `depends_on`;
    explicit declarations are preserved for the compiler's agreement check.
    Unreadable/invalid SQL is left for the compiler to report with YAML context.
    """
    # Local imports avoid a cycle (paths imports ConfigError from here; sql_models
    # is dependency-free beyond jinja2).
    from ..paths import resolve_within_project
    from ..sql_models import SqlModelError, discover_refs, read_sql_source

    for model in models:
        transform = model.transform
        if (
            transform is None
            or transform.type != "sql"
            or not transform.path
            or model.depends_on
        ):
            continue
        try:
            resolved = resolve_within_project(
                transform.path, project_dir, surface="transform.path"
            )
            sql_text = read_sql_source(resolved, model_name=model.name)
            refs = discover_refs(sql_text, model_name=model.name)
        except (ConfigError, SqlModelError):
            continue
        if refs:
            model.depends_on = [f"ref('{name}')" for name in refs]


def _parse_yaml_with_document[T: BaseModel](
    path: Path,
    model: type[T],
) -> tuple[T, YamlDocument]:
    document: YamlDocument | None = None
    load_error: ConfigError | None = None
    try:
        with path.open(encoding="utf-8") as f:
            document = parse_yaml_document(f.read())
    except yaml.YAMLError as e:
        load_error = ConfigError(format_yaml_parse_error(path, e))
    except OSError as e:
        load_error = ConfigError(
            f"Could not read YAML configuration file {path}: {e}"
        )
    except YAML_LOAD_FAILURES as e:
        load_error = ConfigError(format_yaml_load_failure(path, e))
    if load_error is not None:
        raise load_error
    assert document is not None
    data: Any = document.data if document.data is not None else {}
    document = document.without_data()
    validation_failure: ConfigError | None = None
    try:
        parsed = model.model_validate(data)
    except ValidationError as e:
        diagnostics = document.format_validation_errors(path, e)
        validation_failure = ConfigError(
            f"Invalid YAML at {path}:\n{diagnostics}"
        )
    if validation_failure is not None:
        data = None
        raise validation_failure
    return parsed, document


def _load_yaml_dir[F: BaseModel, I](
    directory: Path,
    file_model: type[F],
    extract: Callable[[F], Iterable[I]],
    *,
    description: str,
    attach_model_provenance: bool = False,
    postprocess: Callable[[I], None] | None = None,
) -> list[I]:
    if not directory.exists():
        return []
    if directory.is_symlink():
        raise ConfigError(
            f"Refusing to traverse symlinked {description.lower()} directory: "
            f"{directory}"
        )
    if not directory.is_dir():
        raise ConfigError(f"{description} root is not a directory: {directory}")

    def _walk_error(error: OSError) -> None:
        path = error.filename or str(directory)
        raise ConfigError(
            f"Could not traverse {description.lower()} directory {path}: {error}"
        ) from error

    out: list[I] = []
    for root, dirnames, filenames in os.walk(
        directory,
        topdown=True,
        onerror=_walk_error,
        followlinks=False,
    ):
        root_path = Path(root)
        dirnames.sort()
        filenames.sort()
        for dirname in dirnames:
            candidate = root_path / dirname
            if candidate.is_symlink():
                raise ConfigError(
                    f"Refusing to traverse symlinked {description.lower()} "
                    f"directory: {candidate}"
                )
        for filename in filenames:
            if not filename.endswith(".yml"):
                continue
            path = root_path / filename
            _validate_config_file(
                path,
                allowed_root=directory,
                description=description,
            )
            parsed, document = _parse_yaml_with_document(path, file_model)
            items: list[I] = list(extract(parsed))
            if postprocess is not None:
                for item in items:
                    postprocess(item)
            if attach_model_provenance:
                for index, item in enumerate(items):
                    if not isinstance(item, ModelConfig):
                        raise TypeError(
                            "Model YAML provenance can only be attached to ModelConfig"
                        )
                    item._yaml_provenance = YamlProvenance(
                        file_path=path,
                        config_path=("models", index),
                        _document=document,
                    )
            out.extend(items)
    return out


def _validate_config_file(
    path: Path,
    *,
    allowed_root: Path,
    description: str,
) -> None:
    if path.is_symlink():
        raise ConfigError(
            f"Refusing to load {description.lower()} symlink {path}. "
            f"Use a regular YAML file beneath {allowed_root.resolve()}."
        )
    try:
        file_stat = path.lstat()
    except OSError as e:
        raise ConfigError(f"Could not inspect {description.lower()} {path}: {e}") from e
    if not stat.S_ISREG(file_stat.st_mode):
        raise ConfigError(
            f"Refusing to load {description.lower()} {path}: expected a regular "
            "non-symlink file."
        )

    root = allowed_root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ConfigError(
            f"Refusing to load {description.lower()} {path}: it resolves outside "
            f"the allowed configuration root {root}."
        )


def _reject_symlink_directory_components(
    configured: Path,
    project_dir: Path,
    *,
    description: str,
) -> None:
    project_root = Path(os.path.abspath(project_dir))
    lexical = Path(os.path.abspath(configured))
    try:
        parts = lexical.relative_to(project_root).parts
    except ValueError:
        return
    current = project_root
    for part in parts:
        current /= part
        if current.is_symlink():
            raise ConfigError(
                f"Refusing to traverse {description.lower()} with symlink "
                f"component {current}. Configure a real directory beneath "
                f"{project_root}."
            )
