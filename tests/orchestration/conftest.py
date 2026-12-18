import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _isolate_project_config(tmp_path, monkeypatch):
    """Tests must not depend on the repo's configs/retrieval.json or RP_* variables."""
    monkeypatch.setenv("RP_CONFIG", str(tmp_path / "no_project_config.json"))
    for var in [v for v in os.environ if v.startswith("RP_") and v != "RP_CONFIG"]:
        monkeypatch.delenv(var, raising=False)
