"""Chat-model factory for the generator.

Everything downstream takes a LangChain ``BaseChatModel``. Choosing a provider
is a configuration value, so the base LLM (and, in Phase 5, the PEFT-adapted
model) can be swapped without touching the chain or the graph.

Providers:

* ``huggingface`` (default): a local open model run with ``transformers``. The base
  LLM is Qwen2.5 3B Instruct for now. It is the model the PEFT adapter will be
  trained on, so configurations A-D share one base model (the plan's requirement).
  It fits an 8 GB GPU in bf16, and needs no Hugging Face login (not gated).
  Decoding is greedy, so runs are reproducible.
* ``anthropic``: Claude, an optional reference model or LLM judge (paid API).
* ``fake``: canned answers for dry runs and tests.

Environment variables:

* ``RP_LLM_PROVIDER``    ``huggingface`` | ``anthropic`` | ``fake``
* ``RP_LLM_MODEL``       model id (provider default if unset)
* ``RP_LLM_MAX_TOKENS``  output cap per answer (huggingface 512, anthropic 16000)
* ``RP_LLM_EFFORT``      anthropic only: ``low`` | ``medium`` | ``high`` | ``xhigh`` | ``max``

Qwen2.5 3B Instruct is released under the Qwen Research License (non-commercial
use), which covers this course project. Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0,
3 GB) is a lighter drop-in: ``RP_LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct``.
"""

from __future__ import annotations

import os
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel

DEFAULT_PROVIDER = "huggingface"
DEFAULT_MODELS = {
    "huggingface": "Qwen/Qwen2.5-3B-Instruct",
    "anthropic": "claude-opus-5-5",
}
DEFAULT_MAX_TOKENS = {"huggingface": 512, "anthropic": 16_000, "fake": 512}
FAKE_ANSWER = "Dry run: no language model was called. The top passage is cited here [1]."


def _huggingface(model: str | None, max_tokens: int, effort: str | None, **kwargs: Any) -> BaseChatModel:
    """A local Hugging Face causal LM, wrapped as a LangChain chat model.

    The pipeline is built here, not with ``HuggingFacePipeline.from_model_id``,
    so that a PEFT adapter can later be loaded onto ``hf_model`` before wrapping
    it (Phase 5).

    ``kwargs``: ``device_map`` (default ``"auto"``: GPU if available) and
    ``dtype`` (default ``"auto"``: the checkpoint's dtype, bf16 for Qwen2.5).
    """
    try:
        from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "The huggingface provider needs torch, transformers, accelerate and "
            "langchain-huggingface: see requirements-generation.txt"
        ) from exc

    model_id = model or DEFAULT_MODELS["huggingface"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=kwargs.pop("dtype", "auto"), device_map=kwargs.pop("device_map", "auto"),
        # transformers >= 5.2x turns on "hub kernels" by default when the `kernels`
        # package is installed: it downloads optimized layers from the Hub at load
        # time. They need triton, which has no Windows build, and they would make
        # baseline runs depend on remote code. Use the standard layers.
        use_kernels=False,
    )
    generator = pipeline(
        "text-generation", model=hf_model, tokenizer=tokenizer,
        max_new_tokens=max_tokens,
        # greedy: reproducible runs. Clear the sampling defaults from the model's
        # generation_config (Qwen2.5 ships temperature/top_p/top_k) to avoid warnings.
        do_sample=False, temperature=None, top_p=None, top_k=None,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        # ChatHuggingFace's sync path doesn't strip the prompt, so the pipeline must
        return_full_text=False,
    )
    llm = HuggingFacePipeline(pipeline=generator, model_id=model_id)
    return ChatHuggingFace(llm=llm, tokenizer=tokenizer, model_id=model_id, **kwargs)


def _anthropic(model: str | None, max_tokens: int, effort: str | None, **kwargs: Any) -> BaseChatModel:
    """Claude via langchain-anthropic.

    Credentials: ``ant auth login``, or ``ANTHROPIC_API_KEY``. Claude Opus 5.5
    rejects ``temperature``, so runs are not deterministic: record the model id.
    """
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("langchain-anthropic is not installed: pip install -r requirements.txt") from exc
    params: dict[str, Any] = {"model": model or DEFAULT_MODELS["anthropic"], "max_tokens": max_tokens}
    if effort:
        params["reasoning_effort"] = effort
    return ChatAnthropic(**params, **kwargs)


def _fake(model: str | None, max_tokens: int, effort: str | None, **kwargs: Any) -> BaseChatModel:
    """Canned answers for dry runs and tests (no network, no cost)."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    return FakeListChatModel(responses=kwargs.pop("responses", [FAKE_ANSWER]), **kwargs)


PROVIDERS: dict[str, Callable[..., BaseChatModel]] = {
    "huggingface": _huggingface, "anthropic": _anthropic, "fake": _fake,
}


def build_chat_model(provider: str | None = None, model: str | None = None, *,
                     effort: str | None = None, max_tokens: int | None = None,
                     **kwargs: Any) -> BaseChatModel:
    provider = (provider or os.getenv("RP_LLM_PROVIDER") or DEFAULT_PROVIDER).lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{provider}'. Choose one of: {sorted(PROVIDERS)}")
    return PROVIDERS[provider](
        model or os.getenv("RP_LLM_MODEL") or None,
        int(max_tokens or os.getenv("RP_LLM_MAX_TOKENS") or DEFAULT_MAX_TOKENS[provider]),
        effort or os.getenv("RP_LLM_EFFORT") or None,
        **kwargs,
    )


def model_name(llm: Any) -> str:
    for attr in ("model", "model_name", "model_id"):
        value = getattr(llm, attr, None)
        if isinstance(value, str) and value:
            return value
    return type(llm).__name__
