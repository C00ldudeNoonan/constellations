"""Configuration loading raises its own errors, cheaply (issue #877).

Audit SEC-09, SEC-11 and ID-10: a scalar PyYAML resolves but cannot construct,
undecodable bytes and over-deep nesting escaped as raw exceptions the CLI does
not catch; nested aliases made the diagnostics walk exponential; and a `$`
anchor let a name carry a trailing newline.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import yaml

from stel.config import ConfigError, load_project
from stel.config.identifiers import validate_node_name
from stel.config.yaml_diagnostics import parse_yaml_document
from stel.profile import ProfileError, _load_profiles_file
from stel.prompts import validate_prompt_segment

_BAD_TEXT = [
    pytest.param("version: 0x_\n", id="hex-underscore-int"),
    pytest.param("version: 0b_\n", id="binary-underscore-int"),
    pytest.param("when: 2024-02-30\n", id="impossible-date"),
    pytest.param("when: 2024-01-01 25:00:00\n", id="impossible-timestamp"),
    pytest.param("x: " + "[" * 2000 + "]" * 2000 + "\n", id="deep-nesting"),
]


def _project(tmp_path: Path, raw: bytes) -> Path:
    (tmp_path / "stel_project.yml").write_bytes(b"name: p\n" + raw)
    return tmp_path


@pytest.mark.parametrize("text", _BAD_TEXT)
def test_project_yaml_value_failure_is_a_config_error(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError, match=r"stel_project.yml"):
        load_project(_project(tmp_path, text.encode()))


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"note: caf\xe9\n", id="latin1-byte"),
        pytest.param("note: x\n".encode("utf-16"), id="utf16-bom"),
    ],
)
def test_project_yaml_undecodable_bytes_is_a_config_error(tmp_path: Path, raw: bytes) -> None:
    with pytest.raises(ConfigError, match=r"stel_project.yml"):
        load_project(_project(tmp_path, raw))


def test_scalar_construction_failure_does_not_echo_the_value(tmp_path: Path) -> None:
    # A tagged scalar is quoted by PyYAML's ValueError; it may be a credential.
    with pytest.raises(ConfigError) as excinfo:
        load_project(_project(tmp_path, b"api_key: !!int SENSITIVEVALUE\n"))
    assert "SENSITIVEVALUE" not in str(excinfo.value)
    assert "stel_project.yml" in str(excinfo.value)


@pytest.mark.parametrize("text", _BAD_TEXT)
def test_profiles_yaml_value_failure_is_a_profile_error(tmp_path: Path, text: str) -> None:
    path = tmp_path / "profiles.yml"
    path.write_bytes(text.encode())
    with pytest.raises(ProfileError, match=r"profiles.yml"):
        _load_profiles_file(path)


def test_profiles_yaml_undecodable_bytes_is_a_profile_error(tmp_path: Path) -> None:
    path = tmp_path / "profiles.yml"
    path.write_bytes("a: b\n".encode("utf-16"))
    with pytest.raises(ProfileError, match=r"profiles.yml"):
        _load_profiles_file(path)


def _nested_aliases(depth: int) -> str:
    lines = ["l0: &a0 [x, x, x, x, x, x, x, x, x, x]"]
    for level in range(1, depth):
        refs = ", ".join([f"*a{level - 1}"] * 10)
        lines.append(f"l{level}: &a{level} [{refs}]")
    return "\n".join(lines) + "\n"


def test_nested_aliases_are_walked_once() -> None:
    # Eight levels is ten to the eighth paths when walked per path: minutes.
    started = time.monotonic()
    document = parse_yaml_document(_nested_aliases(9))
    assert time.monotonic() - started < 2.0
    assert len(document._positions) < 200


def test_duplicate_key_inside_an_aliased_mapping_is_still_rejected() -> None:
    text = "a: &m\n  k: 1\n  k: 2\nb: *m\n"
    with pytest.raises(yaml.MarkedYAMLError, match="k"):
        parse_yaml_document(text)


@pytest.mark.parametrize("name", ["raw_docs\n", "raw_docs\r\n"])
def test_node_name_rejects_a_trailing_newline(name: str) -> None:
    with pytest.raises(ValueError, match="is invalid"):
        validate_node_name(name, kind="source")


def test_prompt_segment_rejects_a_trailing_newline() -> None:
    with pytest.raises(ValueError, match="is invalid"):
        validate_prompt_segment("v1\n", label="version")


def test_profile_scalar_construction_failure_does_not_echo_the_value(
    tmp_path: Path,
) -> None:
    path = tmp_path / "profiles.yml"
    path.write_text("p:\n  token: !!int SENSITIVEVALUE\n", encoding="utf-8")
    with pytest.raises(ProfileError) as excinfo:
        _load_profiles_file(path)
    assert "SENSITIVEVALUE" not in str(excinfo.value)
