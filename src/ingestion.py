"""
File ingestion and text extraction pipeline.
Supports PDF (PyMuPDF), DOCX (python-docx), and TXT formats with optional OCR fallback.
Detects corrupt, empty, or too-short documents and flags them as parse failures
so they are excluded from scoring and presented clearly to the recruiter.
"""

import os
from pathlib import Path
from typing import Optional, Tuple
import docx
try:
    import pymupdf as fitz
except ImportError:
    import fitz

from src.models import Candidate
from src.utils import logger

# Check optional OCR availability
try:
    import pytesseract
    from PIL import Image
    HAS_OCR = True
except ImportError:
    HAS_OCR = False


MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_TEXT_CHARS = 120
MIN_WORD_COUNT = 30


def extract_text_from_pdf(file_path: str, use_ocr_fallback: bool = True) -> Tuple[str, Optional[str]]:
    """
    Extract text from PDF using PyMuPDF (fitz).
    If extracted text is insufficient and OCR is available, attempts OCR on page images.
    Returns (extracted_text, error_message).
    """
    try:
        doc = fitz.open(file_path)
        pages_text = []
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            text = page.get_text("text")
            pages_text.append(text)
        doc.close()

        extracted = "\n".join(pages_text).strip()

        # If native PDF extraction yielded minimal text, try OCR if enabled
        if len(extracted) < MIN_TEXT_CHARS and use_ocr_fallback and HAS_OCR:
            logger.info(f"Native PDF extraction yielded <{MIN_TEXT_CHARS} chars for {file_path}, attempting OCR...")
            try:
                doc = fitz.open(file_path)
                ocr_pages = []
                for page_idx in range(len(doc)):
                    page = doc[page_idx]
                    pix = page.get_pixmap(dpi=150)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    ocr_text = pytesseract.image_to_string(img)
                    ocr_pages.append(ocr_text)
                doc.close()
                ocr_combined = "\n".join(ocr_pages).strip()
                if len(ocr_combined) > len(extracted):
                    extracted = ocr_combined
            except Exception as ocr_err:
                logger.warning(f"OCR fallback failed (likely Tesseract binary not installed): {ocr_err}")

        return extracted, None
    except Exception as e:
        logger.error(f"PyMuPDF error reading {file_path}: {e}")
        return "", f"PDF parsing error: {str(e)}"


def extract_text_from_docx(file_path: str) -> Tuple[str, Optional[str]]:
    """Extract text from DOCX file using python-docx."""
    try:
        doc = docx.Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # Also extract table text
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n".join(paragraphs).strip(), None
    except Exception as e:
        logger.error(f"DOCX error reading {file_path}: {e}")
        return "", f"DOCX parsing error: {str(e)}"


def extract_text_from_txt(file_path: str) -> Tuple[str, Optional[str]]:
    """Extract text from plaintext file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip(), None
    except Exception as e:
        logger.error(f"TXT error reading {file_path}: {e}")
        return "", f"TXT parsing error: {str(e)}"


def ingest_file(file_path: str, candidate_id: str) -> Candidate:
    """
    Ingest a single candidate file (PDF, DOCX, TXT), perform validation,
    and return an initialized Candidate model.
    """
    path = Path(file_path)
    filename = path.name

    candidate = Candidate(
        candidate_id=candidate_id,
        filename=filename,
    )

    # 1. Size check
    if not path.exists():
        candidate.parse_failed = True
        candidate.parse_error = f"File not found: {filename}"
        return candidate

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        candidate.parse_failed = True
        candidate.parse_error = f"File is empty (0 bytes): {filename}"
        return candidate

    if size_bytes > MAX_FILE_SIZE_BYTES:
        candidate.parse_failed = True
        candidate.parse_error = f"File size ({size_bytes / (1024*1024):.1f}MB) exceeds 10MB limit: {filename}"
        return candidate

    # 2. Format extraction
    ext = path.suffix.lower()
    raw_text = ""
    err: Optional[str] = None

    if ext == ".pdf":
        raw_text, err = extract_text_from_pdf(str(path))
    elif ext in [".docx", ".doc"]:
        raw_text, err = extract_text_from_docx(str(path))
    elif ext in [".txt", ".rtf", ".md"]:
        raw_text, err = extract_text_from_txt(str(path))
    else:
        candidate.parse_failed = True
        candidate.parse_error = f"Unsupported file extension '{ext}'. Supported: .pdf, .docx, .txt"
        return candidate

    if err:
        candidate.parse_failed = True
        candidate.parse_error = err
        return candidate

    # 3. Minimum text threshold check
    words = raw_text.split()
    if len(raw_text.strip()) < MIN_TEXT_CHARS or len(words) < MIN_WORD_COUNT:
        candidate.parse_failed = True
        candidate.parse_error = (
            f"Extracted content too short ({len(raw_text)} chars, {len(words)} words; "
            f"minimum required: {MIN_TEXT_CHARS} chars, {MIN_WORD_COUNT} words). "
            f"Document may be empty, image-only without OCR, or corrupt."
        )
        return candidate

    candidate.raw_text = raw_text
    return candidate
