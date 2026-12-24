from pypdf import PdfReader
from pathlib import Path
from typing import Any
from pypdf.errors import PdfReadError


def load_pdf(file_path: "str") -> list:
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found at: {path}")

    documents: list[dict[str, Any]] = []

    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError(f"PDF is encrypted and cannot be read: {path}")
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            documents.append(
                {
                    "text": text.strip(),
                    "metadata": {
                        "source": str(path),
                        "page": page_num,
                        "file_type": "pdf",
                    },
                }
            )
    except PdfReadError as e:
        raise ValueError(f"Invalid or corrupted PDF file at '{path}': {e}") from e
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Unexpected error reading PDF '{path}': {e}") from e
    return documents


def load_text(file_path: str):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"TXT file not found at: {path}")

    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"Failed to decode TXT file '{path}' as UTF-8: {e}") from e
    except OSError as e:
        raise RuntimeError(f"Error reading TXT file '{path}': {e}") from e

    # 4. Return a document dictionary with metadata
    return {
        "text": content.strip(),
        "metadata": {"source": str(path), "file_type": "txt"},
    }


def load_document(file_path: str):
    path = Path(file_path)

    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(path)

    elif extension == ".txt":
        return load_text(path)

    else:
        raise ValueError(f"Unsupported file type: {extension}")
