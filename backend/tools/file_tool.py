"""
AgentForge AI — File Tool
Read uploaded files and write agent-generated reports to disk.
Supports: .txt, .pdf, .docx, .md
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def read_file(file_path: str) -> str:
    """
    Read content from a file. Supports txt, md, pdf, docx.

    Args:
        file_path: Absolute or relative path to the file

    Returns:
        File content as plain text string

    Raises:
        FileNotFoundError: If file does not exist
        ValueError: If file type is unsupported
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()

    if ext in (".txt", ".md", ".csv", ".json"):
        return _read_text(path)
    elif ext == ".pdf":
        return _read_pdf(path)
    elif ext in (".docx", ".doc"):
        return _read_docx(path)
    else:
        raise ValueError(f"Unsupported file type: '{ext}'")


def write_report(
    content: str,
    filename: Optional[str] = None,
    output_dir: str = "./documents/reports",
) -> str:
    """
    Write a report to disk.

    Args:
        content: Text content to write
        filename: Output filename (auto-generated if None)
        output_dir: Directory to save the report

    Returns:
        Absolute path of saved file
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not filename:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{timestamp}.txt"

    file_path = out_path / filename
    file_path.write_text(content, encoding="utf-8")

    logger.info(f"[FileTool] Report saved: {file_path}")
    return str(file_path.resolve())


def list_documents(directory: str = "./documents") -> list[dict]:
    """
    List all readable documents in a directory.

    Returns:
        List of dicts with name, path, size, type fields
    """
    doc_dir = Path(directory)
    if not doc_dir.exists():
        return []

    supported = {".txt", ".md", ".pdf", ".docx", ".doc", ".csv"}
    docs = []

    for f in doc_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in supported:
            docs.append({
                "name": f.name,
                "path": str(f.resolve()),
                "size_kb": round(f.stat().st_size / 1024, 1),
                "type": f.suffix.lower().lstrip("."),
                "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            })

    docs.sort(key=lambda x: x["modified"], reverse=True)
    return docs


def delete_document(file_path: str) -> bool:
    """
    Safely delete a document file.

    Returns:
        True if deleted, False if not found
    """
    path = Path(file_path)
    if path.exists() and path.is_file():
        path.unlink()
        logger.info(f"[FileTool] Deleted: {file_path}")
        return True
    return False


# ----- Private readers -----

def _read_text(path: Path) -> str:
    """Read plain text file."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _read_pdf(path: Path) -> str:
    """Extract text from PDF using pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages.append(f"[Page {i + 1}]\n{text.strip()}")
        return "\n\n".join(pages) if pages else "[PDF: No extractable text]"
    except ImportError:
        logger.error("[FileTool] pypdf not installed. Run: pip install pypdf")
        return "[PDF reading unavailable — install pypdf]"
    except Exception as e:
        logger.error(f"[FileTool] PDF read error: {e}")
        return f"[PDF read error: {e}]"


def _read_docx(path: Path) -> str:
    """Extract text from DOCX using python-docx."""
    try:
        from docx import Document
        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
    except ImportError:
        logger.error("[FileTool] python-docx not installed. Run: pip install python-docx")
        return "[DOCX reading unavailable — install python-docx]"
    except Exception as e:
        logger.error(f"[FileTool] DOCX read error: {e}")
        return f"[DOCX read error: {e}]"
