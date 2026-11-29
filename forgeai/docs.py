"""Loading and chunking the requester's document folder."""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md", ".csv", ".docx"}


@dataclass
class Doc:
    id: str            # path relative to the folder, posix style
    kind: str          # pdf | text | csv | docx
    text: str
    rows: list[dict] = field(default_factory=list)   # csv only
    columns: list[str] = field(default_factory=list)  # csv only

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass
class Chunk:
    id: str
    doc: str
    text: str
    section: str = ""


def _read_pdf(p: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(p))
    return "\n".join((pg.extract_text() or "") for pg in reader.pages)


def _read_docx(p: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("pip install python-docx to read .docx files") from e
    return "\n".join(par.text for par in docx.Document(str(p)).paragraphs)


def load_docs(folder: str | Path) -> list[Doc]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"document folder not found: {folder}")
    docs: list[Doc] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED:
            continue
        rel = p.relative_to(folder).as_posix()
        ext = p.suffix.lower()
        if ext == ".pdf":
            docs.append(Doc(rel, "pdf", _clean(_read_pdf(p))))
        elif ext == ".docx":
            docs.append(Doc(rel, "docx", _clean(_read_docx(p))))
        elif ext == ".csv":
            raw = p.read_text(encoding="utf-8-sig", errors="replace")
            rows = list(csv.DictReader(io.StringIO(raw)))
            cols = list(rows[0].keys()) if rows else []
            docs.append(Doc(rel, "csv", raw, rows=rows, columns=cols))
        else:
            docs.append(Doc(rel, "text", _clean(p.read_text(encoding="utf-8", errors="replace"))))
    if not docs:
        raise ValueError(f"no supported documents ({', '.join(sorted(SUPPORTED))}) in {folder}")
    return docs


def _clean(t: str) -> str:
    t = t.replace("\r", "")
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


_HEADING = re.compile(r"^(#{1,4}\s+.+|\d+(\.\d+)*[.)]?\s+[A-Z][^.\n]{2,80}|[A-Z][A-Z &/-]{11,60})$")


def _sections(text: str) -> list[tuple[str, str]]:
    """Split into (heading, body) blocks, using heading-looking lines."""
    out: list[tuple[str, str]] = []
    head, buf = "", []
    for line in text.split("\n"):
        if _HEADING.match(line.strip()) and len(line.strip()) < 90:
            if buf and "".join(buf).strip():
                out.append((head, "\n".join(buf).strip()))
            head, buf = line.strip().lstrip("# ").strip(), []
        else:
            buf.append(line)
    if buf and "".join(buf).strip():
        out.append((head, "\n".join(buf).strip()))
    return out or [("", text)]


def chunk_doc(doc: Doc, size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Chunk a document. Prose: section-aware sliding window. CSV: row groups with header."""
    chunks: list[Chunk] = []
    if doc.kind == "csv":
        per = max(2, size // 160)
        for i in range(0, len(doc.rows), per):
            grp = doc.rows[i:i + per]
            body = "\n".join("; ".join(f"{k}: {v}" for k, v in r.items()) for r in grp)
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, body, f"rows {i + 1}-{i + len(grp)}"))
        return chunks
    for head, body in _sections(doc.text):
        paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[-•*]\s|\d+[.)]\s)", body) if p.strip()]
        cur = ""
        for p in paras:
            if len(p) > size:  # very long paragraph: split on sentences
                parts = re.split(r"(?<=[.!?])\s+", p)
            else:
                parts = [p]
            for part in parts:
                if cur and len(cur) + len(part) + 1 > size:
                    chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, (head + "\n" + cur).strip() if head else cur, head))
                    tail = cur[-overlap:] if overlap else ""
                    cur = (tail.split(" ", 1)[-1] + " " + part).strip() if tail else part
                else:
                    cur = (cur + "\n" + part).strip() if cur else part
        if cur:
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, (head + "\n" + cur).strip() if head else cur, head))
    return chunks


def chunk_all(docs: list[Doc], size: int = 800, overlap: int = 120) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_doc(d, size, overlap))
    return out


def inventory(docs: list[Doc], excerpt: int = 500) -> list[dict]:
    """Compact description of the folder, used by the intake interviewer."""
    inv = []
    for d in docs:
        heads = [h for h, _ in _sections(d.text)][:12] if d.kind != "csv" else []
        inv.append({"doc": d.id, "kind": d.kind, "chars": d.chars,
                    "headings": [h for h in heads if h],
                    "columns": d.columns, "rows": len(d.rows),
                    "excerpt": d.text[:excerpt].replace("\n", " ")})
    return inv
