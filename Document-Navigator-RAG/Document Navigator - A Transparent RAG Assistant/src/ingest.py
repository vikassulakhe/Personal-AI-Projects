"""PDF ingestion: extract and clean per-page text from the local PDFs.

Each PDF is read page by page. Text is normalised (de-hyphenation, whitespace
collapse) so that downstream chunking and retrieval are not polluted by layout
artefacts. The output is a list of page records: ``{file, page, text}``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from . import config


@dataclass(frozen=True)
class PageRecord:
    """A single extracted PDF page."""

    file: str   # filename only, e.g. "policy_shipping_returns.pdf"
    page: int   # 1-based page number
    text: str   # cleaned page text


def _clean_text(raw: str) -> str:
    """Normalise extracted PDF text.

    - Join words split across line breaks by a hyphen ("ship-\\ning" -> "shipping").
    - Convert remaining newlines to spaces.
    - Collapse runs of whitespace.
    """
    if not raw:
        return ""
    # De-hyphenate words broken across lines.
    text = re.sub(r"-\s*\n\s*", "", raw)
    # Newlines -> spaces.
    text = re.sub(r"[\r\n]+", " ", text)
    # Collapse whitespace.
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pdf(path: Path) -> list[PageRecord]:
    """Extract cleaned page records from a single PDF file."""
    reader = PdfReader(str(path))
    records: list[PageRecord] = []
    for page_index, page in enumerate(reader.pages):
        text = _clean_text(page.extract_text() or "")
        if text:
            records.append(PageRecord(file=path.name, page=page_index + 1, text=text))
    return records


def ingest(pdf_dir: Path | None = None) -> list[PageRecord]:
    """Extract cleaned page records from every PDF in ``pdf_dir``.

    Args:
        pdf_dir: Directory of PDFs. Defaults to ``config.PDF_DIR``.

    Returns:
        Page records sorted by filename then page number.
    """
    pdf_dir = pdf_dir or config.PDF_DIR
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    records: list[PageRecord] = []
    for path in sorted(pdf_dir.glob("*.pdf")):
        records.extend(extract_pdf(path))

    if not records:
        raise RuntimeError(f"No extractable text found in {pdf_dir}")
    return records


if __name__ == "__main__":
    pages = ingest()
    print(f"Extracted {len(pages)} pages from {config.PDF_DIR}")
    for rec in pages:
        preview = rec.text[:80].replace("\n", " ")
        print(f"  {rec.file}:{rec.page}  ({len(rec.text)} chars)  {preview}...")
