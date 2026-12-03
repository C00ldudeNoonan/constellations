"""Config must reject what the executor cannot run (issue #843, ALE-860).

Each case below loaded cleanly before the fix and failed -- or corrupted data --
only at the first provider call or warehouse write.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from stel.backends.options import LLMBackendOptions
from stel.config import ConfigError, load_project
from stel.config.model import (
    EmbedConfig,
    EvalConfig,
    FieldConfig,
    LLMTransformConfig,
    ModelConfig,
)

_LONE_SURROGATE = chr(0xD800)

def _llm(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "input_field": "text",
        "id_field": "chunk_id",
        "prompt": "extract",
    }
    base.update(overrides)
    return base

def _model(llm: dict[str, Any] | None = None, fields: list[Any] | None = None) -> dict[str, Any]:
    return {
        "name": "obligations",
        "depends_on": ['ref("chunks")'],
        "llm": llm if llm is not None else _llm(),
        "fields": fields if fields is not None else [{"name": "claim", "type": "string"}],
    }

# (id, model dict, message fragment). Every message names the offending knob.
_CASES: list[tuple[str, dict[str, Any], str]] = [
    (
        "row_id_equals_ordinal",
        _model(_llm(output_cardinality="many", row_id_field="k", ordinal_field="k")),
        "llm.row_id_field and llm.ordinal_field must name different columns",
    ),
    (
        "row_id_equals_ordinal_case_variant",
        _model(_llm(row_id_field="Key", ordinal_field="key")),
        "must name different columns",
    ),
    (
        "id_equals_row_id",
        _model(_llm(id_field="k", row_id_field="k")),
        "llm.id_field and llm.row_id_field must name different columns",
    ),
    (
        "case_variant_fields",
        _model(fields=[{"name": "claim"}, {"name": "Claim"}]),
        "duplicate output fields .compared case-insensitively.",
    ),
    (
        "field_collides_with_id_case_variant",
        _model(fields=[{"name": "CHUNK_ID"}]),
        "collide with generated columns",
    ),
    ("nul_field_name", _model(fields=[{"name": "a\x00b"}]), "NUL character"),
    ("empty_field_name", _model(fields=[{"name": ""}]), "must not be empty"),
    ("blank_field_name", _model(fields=[{"name": "  "}]), "must not be empty"),
    (
        "surrogate_field_name",
        _model(fields=[{"name": "a" + _LONE_SURROGATE}]),
        "field name contains an unpaired surrogate",
    ),
    (
        "surrogate_description",
        _model(fields=[{"name": "a", "description": "x" + _LONE_SURROGATE}]),
        "field description contains an unpaired surrogate",
    ),
    (
        "surrogate_enum_value",
        _model(fields=[{"name": "a", "type": "enum", "values": ["ok", _LONE_SURROGATE]}]),
        "field enum value contains an unpaired surrogate",
    ),
    (
        "surrogate_prompt",
        _model(_llm(prompt="hi " + _LONE_SURROGATE)),
        "llm.prompt contains an unpaired surrogate",
    ),
    (
        "temperature_above_runtime",
        _model(_llm(temperature=1.5)),
        "llm option .temperature. must be between",
    ),
    (
        "max_tokens_above_runtime",
        _model(_llm(max_tokens=65_537)),
        "llm option .max_tokens. must be between",
    ),
    (
        "max_concurrent_above_runtime",
        _model(_llm(max_concurrent=101)),
        "llm option .max_concurrent. must be between",
    ),
    (
        "max_retries_above_runtime",
        _model(_llm(max_retries=21)),
        "llm option .max_retries. must be between",
    ),
]

@pytest.mark.parametrize(("model", "fragment"), [c[1:] for c in _CASES], ids=[c[0] for c in _CASES])
def test_model_config_rejects_what_the_executor_cannot_run(
    model: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(ValidationError, match=fragment):
        ModelConfig.model_validate(model)

@pytest.mark.parametrize(
    "model",
    [
        _model(_llm(temperature=1.5)),
        _model(_llm(row_id_field="k", ordinal_field="k")),
        _model(fields=[{"name": "claim"}, {"name": "Claim"}]),
    ],
    ids=["temperature", "row_id_equals_ordinal", "case_variant_fields"],
)
def test_load_project_raises_config_error_before_any_run(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    (tmp_path / "stel_project.yml").write_text("name: p\n", encoding="utf-8")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.yml").write_text(
        yaml.safe_dump({"version": 2, "models": [model]}), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match=r"m\.yml"):
        load_project(tmp_path)

def test_error_messages_do_not_echo_sensitive_text(tmp_path: Path) -> None:
    secret = "TOP-SECRET-PROMPT"
    model = _model(_llm(prompt=secret + _LONE_SURROGATE))
    (tmp_path / "stel_project.yml").write_text("name: p" + chr(10), encoding="utf-8")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.yml").write_text(
        yaml.safe_dump({"version": 2, "models": [model]}), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="unpaired surrogate") as excinfo:
        load_project(tmp_path)
    assert secret not in str(excinfo.value)

def test_distinct_names_and_in_range_values_still_load() -> None:
    config = ModelConfig.model_validate(
        _model(
            _llm(
                output_cardinality="many",
                temperature=1.0,
                max_tokens=65_536,
                max_concurrent=100,
                max_retries=20,
            ),
            fields=[{"name": "claim"}, {"name": "claim_2"}],
        )
    )
    assert config.llm is not None

def test_config_and_runtime_share_one_set_of_bounds() -> None:
    # A value the config layer admits at its limit must be one the backend
    # option model also admits, and one step past must fail in both.
    at_limit = {
        "temperature": 1.0,
        "max_tokens": 65_536,
        "max_concurrent": 100,
        "max_retries": 20,
    }
    LLMTransformConfig.model_validate(_llm(**at_limit))
    LLMBackendOptions.model_validate({**at_limit, "fields": [{"name": "a"}]})
    for name, value in (
        ("temperature", 1.0001),
        ("max_tokens", 65_537),
        ("max_concurrent", 101),
        ("max_retries", 21),
    ):
        with pytest.raises(ValidationError):
            LLMTransformConfig.model_validate(_llm(**{name: value}))
        with pytest.raises(ValidationError):
            LLMBackendOptions.model_validate({"fields": [{"name": "a"}], name: value})

@pytest.mark.parametrize("name", ["", "   ", "a\x00b", "v" + _LONE_SURROGATE])
def test_embed_names_are_validated(name: str) -> None:
    with pytest.raises(ValidationError, match="vector_field"):
        EmbedConfig.model_validate(
            {"provider": "p", "model": "m", "dimensions": 8, "vector_field": name}
        )

@pytest.mark.parametrize("label", ["a\x00b", "a" + _LONE_SURROGATE])
def test_eval_labels_are_validated(label: str) -> None:
    with pytest.raises(ValidationError, match="eval label"):
        EvalConfig.model_validate(
            {
                "predictions": "p",
                "predicted_field": "a",
                "expected": "e",
                "expected_field": "b",
                "key": "k",
                "labels": [label],
            }
        )

def test_field_config_accepts_ordinary_unicode_names() -> None:
    assert FieldConfig(name="café_ø").name == "café_ø"
