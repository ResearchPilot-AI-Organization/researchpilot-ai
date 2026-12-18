"""Chat-model factory with optional PEFT adapter support.

Providers:
- huggingface: local open-weight language model
- anthropic: optional external language model
- fake: deterministic responses for testing

Environment variables:
- RP_LLM_PROVIDER
- RP_LLM_MODEL
- RP_LLM_MAX_TOKENS
- RP_LLM_EFFORT
- RP_LLM_ADAPTER: optional local PEFT adapter directory
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel


DEFAULT_PROVIDER = "huggingface"

DEFAULT_MODELS = {
    "huggingface": "Qwen/Qwen2.5-3B-Instruct",
    "anthropic": "claude-opus-5-5",
}

DEFAULT_MAX_TOKENS = {
    "huggingface": 512,
    "anthropic": 16_000,
    "fake": 512,
}

FAKE_ANSWER = (
    "Dry run: no language model was called. "
    "The top passage is cited here [1]."
)


def resolve_adapter_path(
    model_id: str,
    adapter_path: str | None = None,
) -> Path | None:
    """Validate an optional local PEFT adapter."""

    selected = (
        os.getenv("RP_LLM_ADAPTER")
        if adapter_path is None
        else adapter_path
    )

    if not selected:
        return None

    path = Path(selected).expanduser()

    config_file = path / "adapter_config.json"

    if not config_file.is_file():
        raise FileNotFoundError(
            f"Adapter configuration not found: {config_file}"
        )

    config = json.loads(
        config_file.read_text(encoding="utf-8")
    )

    adapter_base = config.get("base_model_name_or_path")

    if adapter_base != model_id:
        raise ValueError(
            f"Adapter base model '{adapter_base}' "
            f"does not match '{model_id}'."
        )

    if not any(
        (path / name).is_file()
        for name in (
            "adapter_model.safetensors",
            "adapter_model.bin",
        )
    ):
        raise FileNotFoundError(
            f"Adapter weights not found in {path}"
        )

    return path


def _huggingface(
    model: str | None,
    max_tokens: int,
    effort: str | None,
    **kwargs: Any,
) -> BaseChatModel:
    """Load a local language model with optional PEFT support."""

    try:
        from langchain_huggingface import (
            ChatHuggingFace,
            HuggingFacePipeline,
        )

        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            pipeline,
        )

    except ImportError as exc:
        raise RuntimeError(
            "The huggingface provider needs torch, "
            "transformers, accelerate and "
            "langchain-huggingface: "
            "see requirements-generation.txt"
        ) from exc

    model_id = model or DEFAULT_MODELS["huggingface"]

    adapter_path = resolve_adapter_path(
        model_id,
        kwargs.pop("adapter_path", None),
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=kwargs.pop("dtype", "auto"),
        device_map=kwargs.pop("device_map", "auto"),
        use_kernels=False,
    )

    if adapter_path is not None:

        from researchpilot.peft.infer import attach_adapter

        hf_model = attach_adapter(
            hf_model,
            adapter_path,
        )

    generator = pipeline(
        "text-generation",
        model=hf_model,
        tokenizer=tokenizer,
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=(
            tokenizer.pad_token_id
            or tokenizer.eos_token_id
        ),
        return_full_text=False,
    )

    llm = HuggingFacePipeline(
        pipeline=generator,
        model_id=model_id,
    )

    return ChatHuggingFace(
        llm=llm,
        tokenizer=tokenizer,
        model_id=model_id,
        **kwargs,
    )


def _anthropic(
    model: str | None,
    max_tokens: int,
    effort: str | None,
    **kwargs: Any,
) -> BaseChatModel:
    """Build an optional Anthropic chat model."""

    try:
        from langchain_anthropic import ChatAnthropic

    except ImportError as exc:
        raise RuntimeError(
            "langchain-anthropic is not installed: "
            "pip install -r requirements.txt"
        ) from exc

    params: dict[str, Any] = {
        "model": model or DEFAULT_MODELS["anthropic"],
        "max_tokens": max_tokens,
    }

    if effort:
        params["reasoning_effort"] = effort

    return ChatAnthropic(**params, **kwargs)


def _fake(
    model: str | None,
    max_tokens: int,
    effort: str | None,
    **kwargs: Any,
) -> BaseChatModel:
    """Return canned responses for testing."""

    from langchain_core.language_models.fake_chat_models import (
        FakeListChatModel,
    )

    return FakeListChatModel(
        responses=kwargs.pop(
            "responses", [FAKE_ANSWER]
        ),
        **kwargs,
    )


PROVIDERS: dict[str, Callable[..., BaseChatModel]] = {
    "huggingface": _huggingface,
    "anthropic": _anthropic,
    "fake": _fake,
}


def build_chat_model(
    provider: str | None = None,
    model: str | None = None,
    *,
    effort: str | None = None,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> BaseChatModel:

    provider = (
        provider
        or os.getenv("RP_LLM_PROVIDER")
        or DEFAULT_PROVIDER
    ).lower()

    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown LLM provider '{provider}'. "
            f"Choose one of: {sorted(PROVIDERS)}"
        )

    return PROVIDERS[provider](
        model or os.getenv("RP_LLM_MODEL") or None,
        int(
            max_tokens
            or os.getenv("RP_LLM_MAX_TOKENS")
            or DEFAULT_MAX_TOKENS[provider]
        ),
        effort or os.getenv("RP_LLM_EFFORT") or None,
        **kwargs,
    )


def model_name(llm: Any) -> str:

    for attr in (
        "model",
        "model_name",
        "model_id",
    ):

        value = getattr(llm, attr, None)

        if isinstance(value, str) and value:
            return value

    return type(llm).__name__