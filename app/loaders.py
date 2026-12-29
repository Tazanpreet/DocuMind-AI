"""Document loaders. Each returns a list of (page_or_section_number, text)."""
import io
from pathlib import Path


def load_pdf(data: bytes):
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def load_docx(data: bytes):
    import docx
    d = docx.Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    # docx has no pages; group ~40 paragraphs per "section"
    return [(i // 40 + 1, "\n".join(parts[i:i + 40])) for i in range(0, len(parts), 40)]


def load_text(data: bytes):
    text = data.decode("utf-8", errors="ignore")
    paras = text.split("\n\n")
    return [(i // 15 + 1, "\n\n".join(paras[i:i + 15])) for i in range(0, len(paras), 15)]


def load_any(filename: str, data: bytes):
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return load_pdf(data)
    if ext == ".docx":
        return load_docx(data)
    if ext in {".txt", ".md", ".csv", ".log"}:
        return load_text(data)
    raise ValueError(f"Unsupported file type: {ext}")
