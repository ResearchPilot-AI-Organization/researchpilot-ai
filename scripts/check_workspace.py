"""Pre-commit workspace check: right branch, in sync with main, no teammates' files touched,
no data/adapters/stray files about to be committed.

    python scripts/check_workspace.py                  # checks as Member 2
    python scripts/check_workspace.py --member 1
    python scripts/check_workspace.py --no-fetch       # offline

Exit code 0 = safe to commit, 1 = something must be fixed first ([FAIL] lines: on main,
data/model/secret or >5 MB files staged, nested clone). Teammates' files only warn.
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LARGE_BYTES = 5 * 1024 * 1024

# Path patterns each member owns (first match wins; checked in order).
OWNERS: list[tuple[str, int]] = [
    ("src/researchpilot/retrieval/baseline.py", 3),
    ("src/researchpilot/peft/build_dataset.py", 1), ("tests/peft/test_dataset_builder.py", 1),
    ("src/researchpilot/retrieval/*", 2), ("src/researchpilot/peft/*", 2),
    ("tests/retrieval/*", 2), ("tests/peft/*", 2),
    ("scripts/run_agentic.py", 2), ("scripts/export_index.py", 2), ("scripts/run_full_evaluation.py", 2),
    ("scripts/check_workspace.py", 2), ("configs/*", 2), ("eval/gold_queries.jsonl", 2), ("eval/hard_*", 2),
    ("eval/results/*", 2), ("docs/retrieval.md", 2), ("docs/peft.md", 2), ("docs/research_state_proposal.md", 2),
    ("notebooks/peft*", 2), ("requirements-retrieval.txt", 2), ("requirements-peft.txt", 2),
    (".github/workflows/retrieval-tests.yml", 2),
    ("src/researchpilot/ingestion/*", 1), ("src/researchpilot/graph/*", 1),
    ("tests/test_corpus.py", 1), ("tests/test_ingestion.py", 1), ("tests/test_query_*", 1),
    ("docs/corpus_*", 1), ("docs/final_quality_report.json", 1), ("docs/ingestion_and_query.md", 1),
    ("README.md", 1), ("requirements.txt", 1),
    ("src/researchpilot/intelligence/*", 3), ("scripts/run_baseline.py", 3), ("tests/test_baseline.py", 3),
    ("requirements-generation.txt", 3), ("eval/baseline_questions.json", 3),
]
SHARED = {"src/researchpilot/contracts.py", ".gitignore", "src/researchpilot/__init__.py"}
NEVER_COMMIT = ["data/*", "adapters/*", "*.zip", "*.safetensors", "*.bin", "*.pt", "*.sqlite3", "*/chroma/*",
                "*.env", ".env*", "*/__pycache__/*"]
# The PEFT dataset handover is small (about 1.5 MB) and versioned on purpose, so training can use the repo copy.
COMMITTABLE_DATA = {"data/peft/train.jsonl", "data/peft/val.jsonl", "data/peft/handover_manifest.json",
                    "data/peft/HANDOVER.md"}


def owner(path: str) -> int | None:
    if path in SHARED:
        return None
    for pattern, member in OWNERS:
        if fnmatch.fnmatch(path, pattern):
            return member
    return None


def git(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=check)


@dataclass
class Result:
    ok: list[str] = field(default_factory=list)
    warn: list[str] = field(default_factory=list)
    fail: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"[OK]   {m}" for m in self.ok] + [f"[WARN] {m}" for m in self.warn] + [f"[FAIL] {m}" for m in self.fail]
        lines.append("")
        lines.append("RESULT: " + ("FIX THE [FAIL] ITEMS BEFORE COMMITTING" if self.fail else
                                   "safe to commit" + (" (review warnings)" if self.warn else "")))
        return "\n".join(lines)


def _status() -> list[tuple[str, str]]:
    out = git("status", "--porcelain=v1", "-uall").stdout
    rows = []
    for line in out.splitlines():
        code, path = line[:2], line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        rows.append((code, path.strip('"')))
    return rows


def _line_endings_only(path: str) -> bool:
    return git("diff", "--quiet", "--ignore-cr-at-eol", "--ignore-space-at-eol", "--", path).returncode == 0


def check(member: int = 2, fetch: bool = True, base: str = "origin/main") -> Result:
    r = Result()
    if git("rev-parse", "--is-inside-work-tree").returncode != 0:
        r.fail.append(f"{ROOT} is not a git repository (did you download a zip instead of cloning?)")
        return r

    branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch in {"main", "master"}:
        r.fail.append(f"you are on '{branch}': create a feature branch first (git checkout -b feature/...)")
    elif branch == "HEAD":
        r.fail.append("detached HEAD: check out a branch")
    else:
        r.ok.append(f"on branch '{branch}'")

    if fetch:
        git("fetch", "--quiet", "origin", "main")
    if git("rev-parse", "--verify", "--quiet", base).returncode == 0:
        behind, ahead = (int(x) for x in git("rev-list", "--left-right", "--count", f"{base}...HEAD").stdout.split())
        if behind:
            r.warn.append(f"{behind} commit(s) behind {base}: run 'git pull origin main' before opening a PR")
        else:
            r.ok.append(f"up to date with {base} ({ahead} commit(s) ahead)")
    else:
        r.warn.append(f"cannot find {base} (no remote or never fetched)")

    nested = [p for p in ROOT.iterdir() if p.is_dir() and (p / ".git").exists() and p != ROOT]
    for p in nested:
        r.fail.append(f"nested git clone inside the repo: {p.name}/ (move it out; never commit it)")

    for code, path in _status():
        staged, unstaged = code[0], code[1]
        full = ROOT / path
        is_untracked = code == "??"
        if path not in COMMITTABLE_DATA and any(fnmatch.fnmatch(path, pat) for pat in NEVER_COMMIT):
            (r.fail if staged not in " ?" else r.warn).append(
                f"{path}: data/model/secret file {'is STAGED' if staged not in ' ?' else 'present'}; never commit it")
            continue
        if full.is_file() and full.stat().st_size > LARGE_BYTES:
            (r.fail if staged not in " ?" else r.warn).append(
                f"{path}: {full.stat().st_size / 1e6:.0f} MB; too large for git")
            continue
        if is_untracked:
            if "/" not in path and full.is_file() and not full.suffix:
                r.warn.append(f"{path}: stray file without extension at the repo root (accidental command output?)")
            continue
        who = owner(path)
        if who is not None and who != member:
            if unstaged == "M" and _line_endings_only(path):
                r.warn.append(f"{path}: only line endings changed (Member {who}'s file); "
                              f"undo with: git checkout -- {path}")
            else:
                r.warn.append(
                    f"{path}: Member {who}'s file is {'staged' if staged not in ' ?' else 'modified'}; "
                    f"make sure that's intended and agreed (undo: git checkout -- {path})")
        elif who is None and path in SHARED:
            r.warn.append(f"{path}: shared file changed; mention it in the PR description")
    if not r.fail and not r.warn and len(r.ok) >= 1:
        r.ok.append("no stray, large, data or teammates' files")
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--member", type=int, choices=[1, 2, 3], default=2)
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    res = check(args.member, fetch=not args.no_fetch)
    print(res.render())
    return 1 if res.fail else 0


if __name__ == "__main__":
    sys.exit(main())
