"""Load and validate the finalized retrieval chunk dataset.

Supported formats: .jsonl, .json (list or {"chunks": [...]}), .parquet, .csv.
Records may be flat or LangChain-style ({"page_content": ..., "metadata": {...}}).
"""

from __future__ import annotations

import hashlib
import json
import logging
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import RetrievalConfig
from .schema import CANONICAL_FIELDS, FIELD_ALIASES, Chunk, canonical_domain

log = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    def __init__(self, report: "ValidationReport"):
        self.report = report
        super().__init__("Chunk dataset failed validation:\n  - " + "\n  - ".join(report.errors))


# --------------------------------------------------------------------------- reading
def read_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Chunk dataset not found at '{path}'. Pass --chunks or set RP_CHUNKS_PATH."
        )
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = []
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
        return records
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("chunks", "data", "records", "items"):
                if isinstance(data.get(key), list):
                    return data[key]
            # any other wrapper: take the largest list of records
            lists = {k: v for k, v in data.items() if isinstance(v, list) and v and isinstance(v[0], dict)}
            if not lists:
                raise ValueError(f"{path}: no list of chunk records found; top-level keys: {list(data)}")
            key = max(lists, key=lambda k: len(lists[k]))
            log.info("Reading records from top-level key '%s'", key)
            return lists[key]
        return list(data)
    if suffix in {".parquet", ".csv"}:
        import pandas as pd

        df = pd.read_parquet(path) if suffix == ".parquet" else pd.read_csv(path)
        df = df.astype(object).where(df.notna(), None)
        return df.to_dict(orient="records")
    raise ValueError(f"Unsupported dataset format '{suffix}' (use .jsonl, .json, .parquet or .csv)")


# --------------------------------------------------------------------------- normalising
def _flatten(record: dict[str, Any]) -> dict[str, Any]:
    """Merge a nested 'metadata' dict into the top level (top level wins)."""
    meta = record.get("metadata")
    if isinstance(meta, dict):
        flat = dict(meta)
        flat.update({k: v for k, v in record.items() if k != "metadata"})
        return flat
    return dict(record)


def resolve_field_map(sample: dict[str, Any], field_map: dict[str, str] | None = None) -> dict[str, str | None]:
    """Decide which source column feeds each canonical field."""
    field_map = field_map or {}
    resolved: dict[str, str | None] = {}
    for canonical in CANONICAL_FIELDS:
        if canonical in field_map:
            resolved[canonical] = field_map[canonical]
            continue
        resolved[canonical] = next((a for a in FIELD_ALIASES[canonical] if a in sample), None)
    return resolved


def _to_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _parse_pages(raw_start: Any, raw_end: Any) -> tuple[int | None, int | None]:
    # Accept lists ([3, 4]) and strings ("3-4") as well as plain ints.
    if isinstance(raw_start, (list, tuple)) and raw_start:
        nums = [n for n in (_to_int(v) for v in raw_start) if n is not None]
        return (min(nums), max(nums)) if nums else (None, None)
    if isinstance(raw_start, str) and "-" in raw_start:
        a, _, b = raw_start.partition("-")
        return _to_int(a), _to_int(b)
    start = _to_int(raw_start)
    end = _to_int(raw_end) if raw_end is not None else start
    return start, end


def normalize_records(
    records: Iterable[dict[str, Any]], field_map: dict[str, str] | None = None
) -> tuple[list[Chunk], dict[str, str | None]]:
    records = [_flatten(r) for r in records]
    if not records:
        return [], resolve_field_map({}, field_map)
    resolved = resolve_field_map(records[0], field_map)
    used = {v for v in resolved.values() if v}
    used.update({"pages"})

    chunks: list[Chunk] = []
    per_paper_counter: Counter[str] = Counter()
    derived_ids = 0
    for rec in records:
        get = lambda key: rec.get(resolved[key]) if resolved[key] else None  # noqa: E731
        paper_id = str(get("paper_id")).strip() if get("paper_id") is not None else ""
        chunk_id = get("chunk_id")
        if chunk_id is None or str(chunk_id).strip() == "":
            # Deterministic fallback so eval labels stay stable between rebuilds.
            chunk_id = f"{paper_id}::chunk_{per_paper_counter[paper_id]:04d}"
            derived_ids += 1
        per_paper_counter[paper_id] += 1

        raw_start = get("page_start")
        if raw_start is None and "pages" in rec:
            raw_start = rec["pages"]
        page_start, page_end = _parse_pages(raw_start, get("page_end"))

        extra = {k: v for k, v in rec.items() if k not in used}
        chunks.append(
            Chunk(
                chunk_id=str(chunk_id).strip(),
                paper_id=paper_id,
                title=str(get("title") or "").strip(),
                text=str(get("text") or "").strip(),
                page_start=page_start,
                page_end=page_end,
                domain=canonical_domain(get("domain")),
                extra=extra,
            )
        )
    if derived_ids:
        log.warning("%d chunks had no chunk_id; derived '<paper_id>::chunk_NNNN' ids", derived_ids)
    return chunks, resolved


# --------------------------------------------------------------------------- validation
@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    field_map: dict[str, str | None] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        s = self.stats
        lines = [
            f"Dataset: {s.get('path')}",
            f"  chunks={s.get('n_chunks')}  papers={s.get('n_papers')}  domains={s.get('domains')}",
            f"  papers per domain={s.get('papers_per_domain')}",
            f"  chunks/paper min/median/max = {s.get('chunks_per_paper')}",
            f"  chars/chunk  min/median/max = {s.get('chars_per_chunk')}",
            f"  field map: {self.field_map}",
            f"  fingerprint: {s.get('fingerprint')}",
        ]
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        for e in self.errors:
            lines.append(f"  ERROR:   {e}")
        lines.append("  STATUS:  " + ("OK" if self.ok else "FAILED"))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings,
                "stats": self.stats, "field_map": self.field_map}


def dataset_fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c.chunk_id):
        h.update(c.chunk_id.encode())
        h.update(b"\x00")
        h.update(hashlib.sha1(c.text.encode()).digest())
    return h.hexdigest()[:16]


def _examples(items: Iterable[str], n: int = 5) -> str:
    items = list(items)
    more = f" (+{len(items) - n} more)" if len(items) > n else ""
    return ", ".join(map(str, items[:n])) + more


def validate_chunks(chunks: list[Chunk], cfg: RetrievalConfig) -> ValidationReport:
    rep = ValidationReport()
    mismatch = rep.errors if cfg.strict else rep.warnings

    if not chunks:
        rep.errors.append("dataset is empty")
        return rep

    ids = Counter(c.chunk_id for c in chunks)
    dupes = [i for i, n in ids.items() if n > 1]
    if dupes:
        rep.errors.append(f"{len(dupes)} duplicate chunk_id values: {_examples(dupes)}")

    for fld in ("paper_id", "title", "text"):
        missing = [c.chunk_id for c in chunks if not getattr(c, fld)]
        if missing:
            rep.errors.append(f"{len(missing)} chunks with empty '{fld}': {_examples(missing)}")

    no_pages = [c.chunk_id for c in chunks if c.page_start is None]
    if no_pages:
        (rep.errors if cfg.require_pages else rep.warnings).append(
            f"{len(no_pages)} chunks without page metadata: {_examples(no_pages)}"
        )
    bad_pages = [c.chunk_id for c in chunks
                 if c.page_start is not None and (c.page_start < 0 or (c.page_end or c.page_start) < c.page_start)]
    if bad_pages:
        rep.errors.append(f"{len(bad_pages)} chunks with invalid page ranges: {_examples(bad_pages)}")

    titles_by_paper: dict[str, set[str]] = defaultdict(set)
    domains_by_paper: dict[str, set[str]] = defaultdict(set)
    chunks_by_paper: Counter[str] = Counter()
    for c in chunks:
        titles_by_paper[c.paper_id].add(c.title)
        domains_by_paper[c.paper_id].add(c.domain or "")
        chunks_by_paper[c.paper_id] += 1
    multi_title = [p for p, t in titles_by_paper.items() if len(t) > 1]
    if multi_title:
        rep.warnings.append(f"{len(multi_title)} papers have >1 distinct title: {_examples(multi_title)}")
    multi_domain = [p for p, d in domains_by_paper.items() if len(d) > 1]
    if multi_domain:
        rep.warnings.append(f"{len(multi_domain)} papers span >1 domain: {_examples(multi_domain)}")

    domain_counts = Counter(c.domain or "<missing>" for c in chunks)
    unknown = sorted(set(domain_counts) - set(cfg.expected_domains))
    if unknown:
        mismatch.append(f"unexpected domain values: {unknown} (expected {list(cfg.expected_domains)})")
    absent = sorted(set(cfg.expected_domains) - set(domain_counts))
    if absent:
        mismatch.append(f"expected domains not present: {absent}")

    n_chunks, n_papers = len(chunks), len(chunks_by_paper)
    if cfg.expected_chunks is not None and n_chunks != cfg.expected_chunks:
        mismatch.append(f"expected {cfg.expected_chunks} chunks, found {n_chunks}")
    if cfg.expected_papers is not None and n_papers != cfg.expected_papers:
        mismatch.append(f"expected {cfg.expected_papers} papers, found {n_papers}")

    lengths = [len(c.text) for c in chunks]
    short = sum(1 for n in lengths if n < 50)
    if short:
        rep.warnings.append(f"{short} chunks shorter than 50 characters")
    per_paper = list(chunks_by_paper.values())
    papers_per_domain = Counter()
    for p, ds in domains_by_paper.items():
        papers_per_domain[sorted(ds)[0] or "<missing>"] += 1

    rep.stats = {
        "n_chunks": n_chunks,
        "n_papers": n_papers,
        "domains": dict(domain_counts),
        "papers_per_domain": dict(papers_per_domain),
        "chunks_per_paper": (min(per_paper), int(statistics.median(per_paper)), max(per_paper)),
        "chars_per_chunk": (min(lengths), int(statistics.median(lengths)), max(lengths)),
        "fingerprint": dataset_fingerprint(chunks),
    }
    return rep


def load_chunks(cfg: RetrievalConfig, raise_on_error: bool = True) -> tuple[list[Chunk], ValidationReport]:
    """Read, normalise and validate the dataset in one call."""
    records = read_records(cfg.chunks_path)
    chunks, resolved = normalize_records(records, cfg.field_map)
    missing = [k for k in ("paper_id", "title", "text") if not resolved.get(k)]
    report = validate_chunks(chunks, cfg) if not missing else ValidationReport()
    report.field_map = resolved
    report.stats["path"] = str(cfg.chunks_path)
    if missing:
        sample_keys = sorted(_flatten(records[0]).keys()) if records else []
        report.errors.append(
            f"could not find columns for {missing}; dataset fields are {sample_keys}. "
            "Map them with --field-map canonical=source (e.g. text=body)."
        )
    if raise_on_error and not report.ok:
        raise DatasetValidationError(report)
    return chunks, report
