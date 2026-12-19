"""scripts/check_workspace.py on throwaway git repositories."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_workspace.py"


def _load(root: Path):
    spec = importlib.util.spec_from_file_location("check_workspace_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.ROOT = root
    return mod


def git(root, *args):
    subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=t", *args], cwd=root, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src/researchpilot/ingestion").mkdir(parents=True)
    (root / "src/researchpilot/retrieval").mkdir(parents=True)
    (root / "src/researchpilot/ingestion/chunking.py").write_text("a = 1\nb = 2\n")
    (root / "src/researchpilot/retrieval/graph.py").write_text("x = 1\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "init")
    return root


def test_main_branch_fails(repo):
    res = _load(repo).check(fetch=False)
    assert any("you are on 'main'" in m for m in res.fail)


def test_clean_feature_branch_passes(repo):
    git(repo, "checkout", "-qb", "feature/x")
    (repo / "src/researchpilot/retrieval/graph.py").write_text("x = 2\n")
    res = _load(repo).check(member=2, fetch=False)
    assert not res.fail and any("feature/x" in m for m in res.ok)


def test_line_ending_only_change_to_teammate_file_is_explained(repo):
    git(repo, "checkout", "-qb", "feature/x")
    p = repo / "src/researchpilot/ingestion/chunking.py"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    res = _load(repo).check(member=2, fetch=False)
    assert any("only line endings" in m and "git checkout --" in m for m in res.warn)


def test_real_change_to_teammate_file_warns(repo):
    git(repo, "checkout", "-qb", "feature/x")
    (repo / "src/researchpilot/ingestion/chunking.py").write_text("a = 99\n")
    res = _load(repo).check(member=2, fetch=False)
    assert any("Member 1's file" in m for m in res.warn) and not res.fail


def test_staged_data_large_and_stray_files(repo):
    git(repo, "checkout", "-qb", "feature/x")
    (repo / "data").mkdir()
    (repo / "data/x.json").write_text("{}")
    (repo / "big.csv").write_bytes(b"0" * (6 * 1024 * 1024))
    (repo / "python").write_text("oops")
    git(repo, "add", "-f", "data/x.json", "big.csv")
    res = _load(repo).check(member=2, fetch=False)
    assert any("data/x.json" in m and "STAGED" in m for m in res.fail)
    assert any("big.csv" in m and "too large" in m for m in res.fail)
    assert any(m.startswith("python:") and "stray" in m for m in res.warn)


def test_peft_handover_files_may_be_committed(repo):
    git(repo, "checkout", "-qb", "feature/x")
    (repo / "data/peft").mkdir(parents=True)
    for name in ["train.jsonl", "val.jsonl", "handover_manifest.json", "HANDOVER.md", "dataset.jsonl"]:
        (repo / "data/peft" / name).write_text("{}\n")
    git(repo, "add", "-f", "data/peft")
    res = _load(repo).check(member=2, fetch=False)
    flagged = " ".join(res.fail)
    assert "data/peft/train.jsonl" not in flagged and "data/peft/handover_manifest.json" not in flagged
    assert "data/peft/dataset.jsonl" in flagged                     # the raw build still stays out


def test_nested_clone_fails(repo):
    git(repo, "checkout", "-qb", "feature/x")
    (repo / "researchpilot-ai" / ".git").mkdir(parents=True)
    res = _load(repo).check(fetch=False)
    assert any("nested git clone" in m for m in res.fail)


def test_not_a_repo(tmp_path):
    res = _load(tmp_path).check(fetch=False)
    assert res.fail and "not a git repository" in res.fail[0]
