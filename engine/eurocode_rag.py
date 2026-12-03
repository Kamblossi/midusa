"""Local Eurocode & Kenya Building Code Corpus Indexer (BM25/TF-IDF over PDF, MD, TXT, JSON)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "docs" / "Eurocodes"
DEFAULT_INDEX_DIR = REPO_ROOT / "workspaces" / ".eurocode_index"

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".json"}
CHUNK_TARGET_CHARS = 1100
CHUNK_OVERLAP_CHARS = 160

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "shall", "should", "may", "can", "will", "not", "but", "into", "such",
    "than", "then", "when", "where", "which", "who", "whom", "whose", "what",
    "have", "has", "had", "been", "being", "their", "there", "these", "those",
    "each", "other", "more", "most", "some", "only", "also", "all", "any",
    "use", "used", "using", "per", "part", "section", "general", "rules",
}

_EUROCODE_ID_RE = re.compile(r"\b(?:KS\s+)?EN\s*199\d(?:-\d+){0,2}\b", re.IGNORECASE)
_CLAUSE_HINT_RE = re.compile(
    r"(?:(?:Clause|Section|Table|Figure|Annex)\s+[A-Z0-9]+(?:\.[0-9]+)*(?:[A-Z])?|"
    r"§\s*\d+(?:\.\d+)*|"
    r"^\s*\d+\.\d+(?:\.\d+)*\s+[A-Z][^\n]{3,60})",
    re.IGNORECASE | re.MULTILINE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def detect_pdf_backend() -> str | None:
    """Return the first available PDF text-extraction library (preferring pymupdf for speed)."""
    try:
        import pymupdf  # noqa: F401
        return "pymupdf"
    except ImportError:
        pass
    try:
        import fitz  # noqa: F401
        return "pymupdf"
    except ImportError:
        pass
    try:
        import pypdf  # noqa: F401
        return "pypdf"
    except ImportError:
        pass
    try:
        import pdfplumber  # noqa: F401
        return "pdfplumber"
    except ImportError:
        pass
    return None


def _extract_pdf_pages(path: Path, backend: str | None) -> list[tuple[int, str]]:
    if backend is None:
        return []
    try:
        if backend == "pymupdf":
            try:
                import pymupdf as fitz_mod
            except ImportError:
                import fitz as fitz_mod
            pages: list[tuple[int, str]] = []
            with fitz_mod.open(str(path)) as doc:
                for idx, page in enumerate(doc, start=1):
                    text = page.get_text("text") or ""
                    if text.strip():
                        pages.append((idx, text))
            return pages
        if backend == "pypdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path), strict=False)
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                if text.strip():
                    pages.append((idx, text))
            return pages
        if backend == "pdfplumber":
            import pdfplumber
            pages = []
            with pdfplumber.open(str(path)) as pdf:
                for idx, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        pages.append((idx, text))
            return pages
    except Exception as exc:
        logger.warning("Failed to extract PDF %s via %s: %s", path.name, backend, exc)
    return []


def _flatten_json_text(obj: Any, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            lines.extend(_flatten_json_text(v, key_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            lines.extend(_flatten_json_text(item, f"{prefix}[{idx}]"))
    elif obj is not None:
        val = str(obj).strip()
        if val:
            lines.append(f"{prefix}: {val}" if prefix else val)
    return lines


def _extract_document_pages(path: Path, pdf_backend: str | None) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf_pages(path, pdf_backend)
    if suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [(1, text)] if text.strip() else []
    if suffix == ".json":
        raw = path.read_text(encoding="utf-8", errors="replace")
        try:
            data = json.loads(raw)
            flattened = "\n".join(_flatten_json_text(data))
            return [(1, flattened)] if flattened.strip() else []
        except json.JSONDecodeError:
            return [(1, raw)] if raw.strip() else []
    return []


def _extract_clause_hint(text: str, doc_name: str) -> str:
    code_match = _EUROCODE_ID_RE.search(doc_name) or _EUROCODE_ID_RE.search(text[:300])
    code_prefix = re.sub(r"\s+", " ", code_match.group(0)).upper() if code_match else ""
    clause_match = _CLAUSE_HINT_RE.search(text)
    clause_part = ""
    if clause_match:
        clause_part = re.sub(r"\s+", " ", clause_match.group(0)).strip()
        if len(clause_part) > 64:
            clause_part = clause_part[:61].rstrip() + "..."
    if code_prefix and clause_part:
        return f"{code_prefix} · {clause_part}"
    if clause_part:
        return clause_part
    if code_prefix:
        return code_prefix
    return Path(doc_name).stem


def _chunk_text(text: str, target_chars: int = CHUNK_TARGET_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    cleaned = re.sub(r"\r\n?", "\n", text)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        return []
    if len(cleaned) <= target_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + target_chars)
        if end < n:
            split_at = cleaned.rfind("\n", start + target_chars // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(". ", start + target_chars // 2, end)
            if split_at != -1 and split_at > start:
                end = split_at + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())
    out: list[str] = []
    for tok in tokens:
        if len(tok) <= 1 or tok in _STOPWORDS:
            continue
        out.append(tok)
        if "." in tok or "-" in tok:
            for sub in re.split(r"[._-]+", tok):
                if len(sub) > 1 and sub not in _STOPWORDS:
                    out.append(sub)
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _discover_corpus_files(corpus_dir: Path) -> list[Path]:
    if not corpus_dir.is_dir():
        return []
    files = [
        p for p in sorted(corpus_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def _load_json_safe(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def index_eurocodes(
    corpus_dir: Path | str | None = None,
    index_dir: Path | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Incrementally index Eurocode documents (.pdf, .md, .txt, .json) into a local JSON cache."""
    t0 = time.perf_counter()
    cdir = Path(corpus_dir) if corpus_dir is not None else DEFAULT_CORPUS_DIR
    idir = Path(index_dir) if index_dir is not None else DEFAULT_INDEX_DIR
    idir.mkdir(parents=True, exist_ok=True)

    manifest_path = idir / "manifest.json"
    chunks_path = idir / "chunks.json"

    old_manifest = {} if force else _load_json_safe(manifest_path, {})
    old_files_meta: dict[str, dict[str, Any]] = old_manifest.get("files", {}) if isinstance(old_manifest, dict) else {}
    old_chunks: list[dict[str, Any]] = [] if force else _load_json_safe(chunks_path, [])
    if not isinstance(old_chunks, list):
        old_chunks = []

    pdf_backend = detect_pdf_backend()
    discovered = _discover_corpus_files(cdir)

    chunks_by_rel: dict[str, list[dict[str, Any]]] = {}
    for ch in old_chunks:
        rel = ch.get("rel_path")
        if isinstance(rel, str):
            chunks_by_rel.setdefault(rel, []).append(ch)

    new_files_meta: dict[str, dict[str, Any]] = {}
    updated_files = 0
    skipped_files = 0
    unreadable_pdfs: list[str] = []

    current_rels: set[str] = set()
    total_files = len(discovered)
    for file_idx, fpath in enumerate(discovered, start=1):
        rel = str(fpath.relative_to(cdir)).replace("\\", "/")
        current_rels.add(rel)
        stat = fpath.stat()
        prev = old_files_meta.get(rel)

        # Fast-path skip if size + mtime match and chunks exist
        if (
            not force
            and prev
            and prev.get("size_bytes") == stat.st_size
            and prev.get("mtime_ns") == stat.st_mtime_ns
            and rel in chunks_by_rel
        ):
            new_files_meta[rel] = prev
            skipped_files += 1
            continue

        file_hash = _sha256_file(fpath)
        if (
            not force
            and prev
            and prev.get("sha256") == file_hash
            and rel in chunks_by_rel
        ):
            prev_updated = dict(prev)
            prev_updated["mtime_ns"] = stat.st_mtime_ns
            new_files_meta[rel] = prev_updated
            skipped_files += 1
            continue

        logger.info("Indexing [%d/%d] %s", file_idx, total_files, rel)
        pages = _extract_document_pages(fpath, pdf_backend)
        if fpath.suffix.lower() == ".pdf" and not pages:
            unreadable_pdfs.append(rel)

        doc_chunks: list[dict[str, Any]] = []
        for page_num, page_text in pages:
            for idx, piece in enumerate(_chunk_text(page_text)):
                doc_chunks.append(
                    {
                        "rel_path": rel,
                        "doc_name": fpath.name,
                        "page": page_num,
                        "chunk_idx": idx,
                        "clause_hint": _extract_clause_hint(piece, fpath.name),
                        "text": piece,
                    }
                )
        chunks_by_rel[rel] = doc_chunks
        new_files_meta[rel] = {
            "doc_name": fpath.name,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": file_hash,
            "chunks": len(doc_chunks),
        }
        updated_files += 1

    removed_files = 0
    for old_rel in list(chunks_by_rel.keys()):
        if old_rel not in current_rels:
            del chunks_by_rel[old_rel]
            removed_files += 1

    all_chunks: list[dict[str, Any]] = []
    for rel in sorted(chunks_by_rel.keys()):
        all_chunks.extend(chunks_by_rel[rel])

    now_iso = _utc_now_iso()
    elapsed_s = round(time.perf_counter() - t0, 3)
    manifest_payload = {
        "corpus_dir": str(cdir),
        "indexed_at_utc": now_iso,
        "last_indexed_at": now_iso,
        "pdf_backend": pdf_backend,
        "indexed_files": len(new_files_meta),
        "total_chunks": len(all_chunks),
        "chunk_count": len(all_chunks),
        "is_indexed": len(all_chunks) > 0,
        "files": new_files_meta,
    }
    chunks_path.write_text(json.dumps(all_chunks, ensure_ascii=False), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "status": "ok" if discovered else "empty",
        "corpus_dir": str(cdir),
        "index_dir": str(idir),
        "corpus_exists": cdir.is_dir(),
        "corpus_file_count": len(discovered),
        "indexed_files": len(new_files_meta),
        "total_chunks": len(all_chunks),
        "chunk_count": len(all_chunks),
        "is_indexed": len(all_chunks) > 0,
        "updated_files": updated_files,
        "skipped_files": skipped_files,
        "removed_files": removed_files,
        "pdf_backend": pdf_backend,
        "unreadable_pdfs": unreadable_pdfs,
        "indexed_at_utc": now_iso,
        "last_indexed_at": now_iso,
        "elapsed_s": elapsed_s,
    }


def get_corpus_status(
    corpus_dir: Path | str | None = None,
    index_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Return current Eurocode corpus and local index status without mutating the index."""
    cdir = Path(corpus_dir) if corpus_dir is not None else DEFAULT_CORPUS_DIR
    idir = Path(index_dir) if index_dir is not None else DEFAULT_INDEX_DIR
    manifest = _load_json_safe(idir / "manifest.json", {})
    if not isinstance(manifest, dict):
        manifest = {}

    discovered = _discover_corpus_files(cdir)
    files_meta = manifest.get("files", {}) if isinstance(manifest.get("files"), dict) else {}
    indexed_files = int(manifest.get("indexed_files", 0) or 0)
    total_chunks = int(manifest.get("chunk_count", manifest.get("total_chunks", 0)) or 0)
    last_indexed = manifest.get("last_indexed_at") or manifest.get("indexed_at_utc")
    needs_reindex = len(discovered) != len(files_meta) or (len(discovered) > 0 and total_chunks == 0)
    is_indexed = total_chunks > 0 and (idir / "chunks.json").is_file()

    return {
        "corpus_dir": str(cdir),
        "index_dir": str(idir),
        "corpus_exists": cdir.is_dir(),
        "corpus_file_count": len(discovered),
        "indexed_files": indexed_files,
        "total_chunks": total_chunks,
        "chunk_count": total_chunks,
        "is_indexed": is_indexed,
        "pdf_backend": detect_pdf_backend(),
        "indexed_at_utc": last_indexed,
        "last_indexed_at": last_indexed,
        "needs_reindex": needs_reindex,
        "files": [
            {"doc_name": meta.get("doc_name", rel), "chunks": meta.get("chunks", 0), "size_bytes": meta.get("size_bytes", 0)}
            for rel, meta in sorted(files_meta.items())
        ],
    }


_BOILERPLATE_PHRASES = (
    "interpretative documents",
    "art. 12 of the cpd",
    "etags/etas",
    "national annex may contain",
    "this european standard shall be given the status",
    "foreword",
    "table of contents",
)


def _detect_rag_domain(query: str) -> str:
    low = (query or "").lower()
    if any(w in low for w in ("bridge", "culvert", "stream", "abutment", "scour", "footbridge", "crossing")):
        return "bridge"
    if any(w in low for w in ("tank", "water", "tower", "reservoir", "silo")):
        return "water_tower"
    if any(w in low for w in ("footpath", "pavement", "winkler", "subgrade", "kerb", "retaining")):
        return "footpath_civil"
    if any(w in low for w in ("house", "building", "storey", "story", "container", "warehouse", "masonry")):
        return "building"
    return "general"


def query_eurocodes(
    query: str,
    top_k: int = 5,
    corpus_dir: Path | str | None = None,
    index_dir: Path | str | None = None,
    auto_index: bool = True,
) -> list[dict[str, Any]]:
    """Query the indexed Eurocode corpus and return top-k structured clause snippets."""
    cdir = Path(corpus_dir) if corpus_dir is not None else DEFAULT_CORPUS_DIR
    idir = Path(index_dir) if index_dir is not None else DEFAULT_INDEX_DIR
    chunks_path = idir / "chunks.json"

    if auto_index and not chunks_path.is_file():
        index_eurocodes(corpus_dir=cdir, index_dir=idir, force=False)

    chunks = _load_json_safe(chunks_path, [])
    if not isinstance(chunks, list) or not chunks:
        return []

    q_tokens = _tokenize(query)
    if not q_tokens:
        return []

    q_code_refs = {re.sub(r"\s+", " ", m.group(0)).upper() for m in _EUROCODE_ID_RE.finditer(query)}
    q_counts = Counter(q_tokens)

    doc_tokens_list: list[list[str]] = []
    df: Counter[str] = Counter()
    total_len = 0
    for ch in chunks:
        combined = f"{ch.get('doc_name', '')} {ch.get('clause_hint', '')} {ch.get('text', '')}"
        toks = _tokenize(combined)
        doc_tokens_list.append(toks)
        total_len += len(toks)
        for t in set(toks):
            df[t] += 1

    n_docs = len(chunks)
    avgdl = max(1.0, total_len / max(1, n_docs))
    k1 = 1.5
    b = 0.75

    scored: list[tuple[float, dict[str, Any]]] = []
    for ch, d_toks in zip(chunks, doc_tokens_list):
        if not d_toks:
            continue
        tf = Counter(d_toks)
        dl = len(d_toks)
        score = 0.0
        for term, q_freq in q_counts.items():
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((f * (k1 + 1.0)) / denom) * (1.0 + 0.1 * (q_freq - 1))

        if score <= 0.0:
            continue

        # Boost exact Eurocode standard reference matches (e.g. EN 1991-4, EN 1998-4)
        doc_upper = f"{ch.get('doc_name', '')} {ch.get('clause_hint', '')}".upper()
        for ref in q_code_refs:
            if ref in doc_upper:
                score *= 1.35

        # Down-rank front-matter / CPD foreword boilerplate
        raw_text = str(ch.get("text", "")).strip()
        low_text = raw_text.lower()
        page_num = int(ch.get("page", 1) or 1)
        if page_num <= 10 and any(bp in low_text for bp in _BOILERPLATE_PHRASES):
            score *= 0.15

        # Domain-aware Eurocode part boosts / penalties
        rag_domain = _detect_rag_domain(query)
        if rag_domain == "bridge":
            if any(c in doc_upper for c in ("EN 1991-2", "EN 1992-2", "EN 1993-2", "EN 1997-1")):
                score *= 2.0
            elif any(c in doc_upper for c in ("EN 1992-1-1", "EN 1990", "EN 1991-1-5", "EN 1991-1-6")):
                score *= 1.35
            if any(c in doc_upper for c in ("EN 1991-4", "EN 1998-4")):
                score *= 0.20
        elif rag_domain == "water_tower":
            if any(c in doc_upper for c in ("EN 1991-4", "EN 1992-3", "EN 1998-4", "EN 1998-6", "EN 1991-1-4")):
                score *= 1.85
        elif rag_domain == "building":
            if any(c in doc_upper for c in ("EN 1991-1-1", "EN 1992-1-1", "EN 1993-1-1", "EN 1996-1-1", "EN 1998-1")):
                score *= 1.65
        elif rag_domain == "footpath_civil":
            if any(c in doc_upper for c in ("EN 1997-1", "EN 1991-1-1", "EN 1992-1-1", "EN 1990")):
                score *= 1.65

        excerpt = raw_text if len(raw_text) <= 440 else raw_text[:437].rstrip() + "..."
        scored.append(
            (
                score,
                {
                    "doc_name": ch.get("doc_name", ""),
                    "clause_hint": ch.get("clause_hint", ""),
                    "page": int(ch.get("page", 1) or 1),
                    "score": round(score, 4),
                    "excerpt": excerpt,
                },
            )
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[: max(1, top_k)]]
