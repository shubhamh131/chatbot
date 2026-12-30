import pytest
from app.ingestion.loaders import load_pdf, load_text
from pypdf import PdfWriter


def test_load_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    with open(pdf_path, "wb") as file:
        writer.write(file)
    result = load_pdf(pdf_path)

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["metadata"]["page"] == 1
    assert result[0]["metadata"]["file_type"] == "pdf"
    assert result[0]["metadata"]["source"] == str(pdf_path)
    assert isinstance(result[0]["text"], str)


# file_path = "data/documents/DS_Hande_Shubham.pdf"


def test_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    with pdf_path.open("wb") as file:
        writer.write(file)

    result = load_pdf(pdf_path)
    assert result is not None
    assert isinstance(result, list)
    assert len(result) > 0
    assert result[0]["metadata"]["page"] == 1
    assert result[0]["metadata"]["file_type"] == "pdf"
    assert result[0]["metadata"]["source"] == str(pdf_path)
    assert isinstance(result[0]["text"], str)


def test_multi_page_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    writer = PdfWriter()

    num_pages = 3
    for i in range(num_pages):
        writer.add_blank_page(width=300, height=300)
    with open(pdf_path, "wb") as file:
        writer.write(file)

    result = load_pdf(pdf_path)

    assert isinstance(result, list)
    assert len(result) == num_pages
    for idx, doc in enumerate(result, start=1):
        assert doc["metadata"]["page"] == idx
        assert doc["metadata"]["file_type"] == "pdf"
        assert doc["metadata"]["source"] == str(pdf_path)
        assert isinstance(doc["text"], str)
