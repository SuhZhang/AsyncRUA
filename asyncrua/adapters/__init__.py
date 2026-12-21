"""Resolve the policy and the LIBERO backend independently in their own processes."""

from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

from ..native_rua import NativeRUA

PACKAGE = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((PACKAGE / "defaults.json").read_text())
DEFAULT_ADAPTER = DEFAULTS["policy"]["adapter"]


def use_source(directory: str) -> None:
    """Make a local checkout available to this process before importing its adapter."""
    source = PACKAGE.parent / "third_party" / directory
    if not source.is_dir():
        raise FileNotFoundError(
            f"Missing source directory {source}. See the setup instructions in README.md."
        )
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def load_adapter(spec: str, model: str | None, work: Path) -> tuple[type[NativeRUA], str]:
    """An explicit adapter never inherits another policy's checkpoint or Python path."""
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("--adapter expects module:Class")
    defaults = DEFAULTS["policy"] if spec == DEFAULT_ADAPTER else {}
    if source := defaults.get("source"):
        use_source(source)
    adapter = getattr(import_module(module), name)
    if not model:
        checkpoint = defaults.get("checkpoint") or getattr(adapter, "default_checkpoint", None)
        if not checkpoint:
            raise ValueError(f"Specify --model for {spec}")
        model = str(work / "models" / Path(checkpoint).name)
    return adapter, model


def load_simulator_backend() -> ModuleType:
    """Import the shared Panda implementation only inside the simulation worker."""
    backend = DEFAULTS["simulator"]
    if source := backend.get("source"):
        use_source(source)
    return import_module(backend["adapter"])
