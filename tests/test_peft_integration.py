import json

import pytest

from researchpilot.intelligence.model_factory import (
    resolve_adapter_path,
)


BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def create_adapter(tmp_path, base_model=BASE_MODEL):

    config = {
        "base_model_name_or_path": base_model,
        "peft_type": "LORA",
    }

    (tmp_path / "adapter_config.json").write_text(
        json.dumps(config)
    )

    (tmp_path / "adapter_model.safetensors").touch()

    return tmp_path


def test_base_model_without_adapter(monkeypatch):

    monkeypatch.delenv(
        "RP_LLM_ADAPTER",
        raising=False,
    )

    assert resolve_adapter_path(BASE_MODEL) is None


def test_valid_adapter(tmp_path):

    path = create_adapter(tmp_path)

    assert resolve_adapter_path(
        BASE_MODEL, str(path)
    ) == path


def test_adapter_from_environment(
    tmp_path, monkeypatch
):

    path = create_adapter(tmp_path)

    monkeypatch.setenv(
        "RP_LLM_ADAPTER", str(path)
    )

    assert resolve_adapter_path(BASE_MODEL) == path


def test_explicit_base_model_override(
    tmp_path, monkeypatch
):

    path = create_adapter(tmp_path)

    monkeypatch.setenv(
        "RP_LLM_ADAPTER", str(path)
    )

    assert resolve_adapter_path(
        BASE_MODEL, ""
    ) is None


def test_missing_adapter_config(tmp_path):

    with pytest.raises(FileNotFoundError):

        resolve_adapter_path(
            BASE_MODEL, str(tmp_path)
        )


def test_missing_adapter_weights(tmp_path):

    (tmp_path / "adapter_config.json").write_text(
        json.dumps({
            "base_model_name_or_path": BASE_MODEL
        })
    )

    with pytest.raises(FileNotFoundError):

        resolve_adapter_path(
            BASE_MODEL, str(tmp_path)
        )


def test_incompatible_base_model(tmp_path):

    path = create_adapter(
        tmp_path,
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
    )

    with pytest.raises(ValueError):

        resolve_adapter_path(
            BASE_MODEL, str(path)
        )