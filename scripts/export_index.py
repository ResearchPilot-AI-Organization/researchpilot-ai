"""Export the finalized retrieval index (one Chroma collection) as a zip for teammates.

Copies ONLY the collection named in configs/retrieval.json (not the experiment collections)
into a fresh Chroma folder, adds its index manifest and a README, and zips it.

    python scripts/export_index.py                       # -> researchpilot_index.zip
    python scripts/export_index.py --out C:\\temp\\index.zip

Receiver: unzip into the repo root (it creates data/vector_store/chroma/...), then
    set PYTHONPATH=src
    python -m researchpilot.retrieval search "How does Self-RAG decide when to retrieve?" -k 3
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchpilot.retrieval.config import RetrievalConfig  # noqa: E402


def export(cfg: RetrievalConfig, out_zip: Path, page: int = 2_000) -> Path:
    import chromadb
    from chromadb.config import Settings

    src_dir = Path(cfg.persist_dir)
    if not src_dir.is_absolute():
        src_dir = ROOT / src_dir
    src = chromadb.PersistentClient(path=str(src_dir), settings=Settings(anonymized_telemetry=False))
    col = src.get_collection(cfg.collection_name)
    total = col.count()
    if total == 0:
        raise SystemExit(f"Collection '{cfg.collection_name}' is empty")
    print(f"Exporting '{cfg.collection_name}' ({total:,} vectors) from {src_dir}")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "data" / "vector_store" / "chroma"
        stage.mkdir(parents=True)
        dst = chromadb.PersistentClient(path=str(stage), settings=Settings(anonymized_telemetry=False))
        new = dst.create_collection(cfg.collection_name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
        copied = 0
        while copied < total:
            got = col.get(include=["embeddings", "documents", "metadatas"], limit=page, offset=copied)
            if not got["ids"]:
                break
            new.add(ids=got["ids"], embeddings=got["embeddings"], documents=got["documents"],
                    metadatas=got["metadatas"])
            copied += len(got["ids"])
            print(f"  {copied:,}/{total:,}", end="\r")
        print()
        if new.count() != total:
            raise SystemExit(f"Copy incomplete: {new.count()} of {total}")

        manifest = src_dir / f"{cfg.collection_name}.index_manifest.json"
        if manifest.exists():
            shutil.copy2(manifest, stage / manifest.name)
        info = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        del dst, new  # release file handles (needed on Windows)

        cfg_file = ROOT / "configs" / "retrieval.json"
        if cfg_file.exists():  # lets the receiver use the index before the config is merged to main
            (Path(tmp) / "configs").mkdir()
            shutil.copy2(cfg_file, Path(tmp) / "configs" / "retrieval.json")

        readme = Path(tmp) / "INDEX_README.txt"
        readme.write_text(
            f"ResearchPilot retrieval index\n"
            f"exported:         {datetime.now():%Y-%m-%d %H:%M}\n"
            f"collection:       {cfg.collection_name}\n"
            f"vectors:          {total}\n"
            f"embedding model:  {cfg.embedding_model}\n"
            f"embed_with_title: {cfg.embed_with_title}\n"
            f"dataset fingerprint: {info.get('dataset_fingerprint')}\n"
            f"chromadb version: {chromadb.__version__}   (install the same version: pip install chromadb=={chromadb.__version__})\n\n"
            f"How to use:\n"
            f"  1. Unzip into the repo root -> creates data/vector_store/chroma/ and configs/retrieval.json\n"
            f"  2. pip install -r requirements-retrieval.txt  (chromadb=={chromadb.__version__} recommended)\n"
            f"  3. set PYTHONPATH=src\n"
            f"     python -m researchpilot.retrieval search \"How does Self-RAG decide when to retrieve?\" -k 3\n"
            f"The embedding model downloads automatically on first use; queries must use the same model.\n",
            encoding="utf-8")

        out_zip = Path(out_zip).with_suffix("")
        archive = shutil.make_archive(str(out_zip), "zip", root_dir=tmp)
    size_mb = Path(archive).stat().st_size / 1e6
    print(f"Wrote {archive} ({size_mb:.1f} MB)")
    return Path(archive)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Export the finalized Chroma collection as a zip.")
    p.add_argument("--out", type=Path, default=ROOT / "researchpilot_index.zip")
    p.add_argument("--collection", help="default: collection_name from configs/retrieval.json")
    args = p.parse_args(argv)
    cfg = RetrievalConfig.from_env(config_file=ROOT / "configs" / "retrieval.json")
    if args.collection:
        cfg.collection_name = args.collection
    export(cfg, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
