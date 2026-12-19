"""Export ResearchPilot as a static website that shows recorded runs.

    python scripts/export_site.py                      # all finished runs -> site/
    python scripts/export_site.py --runs 3f2a... 91bc...

The website has no server and no language model: visitors explore and replay runs that really
happened on your computer. Passages are shortened to short excerpts, because the papers belong to
their authors. Nothing is uploaded by this script.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXCERPT = 300


def shorten(value):
    """Cut every passage text in a recorded event to an excerpt."""
    if isinstance(value, dict):
        out = {k: shorten(v) for k, v in value.items()}
        if "chunk_id" in out and isinstance(out.get("text"), str) and len(out["text"]) > EXCERPT:
            out["text"] = out["text"][:EXCERPT].rsplit(" ", 1)[0] + " …"
        return out
    return [shorten(v) for v in value] if isinstance(value, list) else value


def export(root: Path, out: Path, only: list[str] | None = None) -> int:
    from researchpilot.ui.evaluation import SETS, load_evaluation, load_questions
    from researchpilot.ui.server import STATIC, load_corpus
    from researchpilot.ui.space import PaperSpace

    store = root / "eval/results"
    saved = [json.loads(p.read_text(encoding="utf-8")) for p in (store / "ui_runs").glob("*.json")]
    saved = [s for s in saved if s["run"]["status"] == "done" and (not only or s["run"]["id"] in only)]
    saved.sort(key=lambda s: -s["run"]["created_at"])
    space = PaperSpace.from_cache(store)

    if out.exists():
        if not (out / "snapshot").is_dir():
            raise SystemExit(f"{out} exists and is not an earlier export. Choose another --out folder.")
        shutil.rmtree(out)
    shutil.copytree(STATIC, out)
    page = (out / "index.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(page.replace("<head>", "<head>\n    <script>window.RP_SNAPSHOT = true;</script>", 1),
                                    encoding="utf-8")

    def write(name: str, data) -> None:
        path = out / "snapshot" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    write("status", {"phase": "snapshot", "error": None, "busy": False, "model": None, "adapter": None, "limits": None})
    write("corpus", load_corpus(root))
    write("space", space.to_dict() if space else None)
    write("evaluation", load_evaluation(root))
    for name in SETS:
        write(f"evaluation/{name}", load_questions(root, name))
    write("runs", [s["run"] for s in saved])
    for s in saved:
        write(f"runs/{s['run']['id']}", shorten(s["events"]))
    for paper in space.papers if space else []:
        write(f"papers/{paper}", {"passages": [], "related": space.related(paper)})
    return len(saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export recorded runs as a static website.")
    parser.add_argument("--out", type=Path, default=ROOT / "site")
    parser.add_argument("--runs", nargs="*", help="run ids to include (default: every finished run)")
    args = parser.parse_args()
    count = export(ROOT, args.out, args.runs)
    print(f"Exported {count} recorded run(s) to {args.out}")
    if not count:
        print("Ask and finish a few questions in the app first, then export again.")
