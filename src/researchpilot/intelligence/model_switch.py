"""Switch between the base model and the trained PEFT adapter while the app runs.

The base weights are loaded once. The adapter is a small set of extra LoRA layers on top of them, so
choosing a model only turns those layers on or off: no restart and no second copy of the model.

``active()`` reads the answer from the model itself, so the interface reports what is really in use
and not only what was requested.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

from .model_factory import model_name, resolve_adapter_path

BASE, ADAPTER = "base", "adapter"
CHOICES = (BASE, ADAPTER)
DEFAULT_ADAPTER_DIR = "adapters/qwen2.5-3b-researchpilot"


class ModelUnavailable(RuntimeError):
    """The requested model cannot be used on this computer."""


class ModelSwitch:
    """Owns one chat model and the optional adapter attached to it.

    Not thread-safe by itself: the engine runs one question at a time and switches before each one.
    """

    def __init__(self, llm: Any, adapter_dir: str | None = None):
        self.llm = llm
        self.adapter_dir = adapter_dir or os.getenv("RP_LLM_ADAPTER") or DEFAULT_ADAPTER_DIR
        self._peft: Any = None               # the PeftModel, once the adapter has been attached

    @property
    def _pipeline(self) -> Any:
        """The Hugging Face pipeline inside the chat model; None for other providers."""
        return getattr(getattr(self.llm, "llm", None), "pipeline", None)

    @property
    def adapter_name(self) -> str:
        return self.adapter_dir.replace("\\", "/").rstrip("/").split("/")[-1]

    def problem(self) -> str | None:
        """Why the adapter cannot be selected, or None when it can."""
        if self._peft is not None:
            return None
        if self._pipeline is None:
            return "The adapter needs the local Hugging Face model."
        if importlib.util.find_spec("peft") is None:
            return 'Install PEFT first: python -m pip install "peft==0.22.0"'
        try:
            resolve_adapter_path(model_name(self.llm), self.adapter_dir)
        except FileNotFoundError:
            return f"The adapter files are not in {self.adapter_dir}."
        except (ValueError, OSError) as exc:
            return str(exc)
        return None

    def options(self) -> list[dict[str, Any]]:
        problem = self.problem()
        return [{"id": BASE, "name": model_name(self.llm), "available": True, "problem": None},
                {"id": ADAPTER, "name": self.adapter_name, "available": problem is None, "problem": problem}]

    def use(self, choice: str) -> Any:
        """Make ``choice`` the model behind the chat model, and return the chat model."""
        if choice not in CHOICES:
            raise ValueError(f"Unknown model '{choice}'.")
        if choice == ADAPTER:
            if self._peft is None:
                self._attach()
            self._peft.base_model.enable_adapter_layers()
        elif self._peft is not None:
            self._peft.base_model.disable_adapter_layers()
        if self.active() != choice:          # never answer with a different model than the one selected
            raise ModelUnavailable(f"Could not switch to the {choice} model.")
        return self.llm

    def active(self) -> str:
        """Which model would answer now, read from the LoRA layers of the loaded network."""
        if self._peft is None:
            return BASE
        from peft.tuners.tuners_utils import BaseTunerLayer

        layers = [m for m in self._peft.modules() if isinstance(m, BaseTunerLayer)]
        return ADAPTER if layers and all(not m.disable_adapters and m.active_adapters for m in layers) else BASE

    def _attach(self) -> None:
        problem = self.problem()
        if problem:
            raise ModelUnavailable(problem)
        from researchpilot.peft.infer import attach_adapter

        path = resolve_adapter_path(model_name(self.llm), self.adapter_dir)
        self._peft = attach_adapter(self._pipeline.model, path)
        self._pipeline.model = self._peft
