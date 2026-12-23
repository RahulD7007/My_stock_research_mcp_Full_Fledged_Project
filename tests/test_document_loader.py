from unittest.mock import MagicMock, patch

import pytest

from stock_research.rag.document_loader import load_pdf_document


@patch("stock_research.rag.document_loader.PdfReader")
def test_load_pdf_document_success(mock_pdf_reader, tmp_path):
    """Test successful PDF text extraction and metadata creation."""

    # Arrange: Create a temporary PDF path.
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    # Create two simulated PDF pages.
    first_page = MagicMock()
    first_page.extract_text.return_value = "BHEL company overview."

    second_page = MagicMock()
    second_page.extract_text.return_value = "BHEL financial performance."

    # Simulate the PDF reader.
    mock_reader_instance = MagicMock()
    mock_reader_instance.pages = [first_page, second_page]

    mock_pdf_reader.return_value = mock_reader_instance

    # Act: Load the PDF.
    documents = load_pdf_document(
        pdf_path=str(pdf_path),
        company="BHEL",
        document_type="annual_report",
        fiscal_year="FY2025-26",
    )

    # Assert: Verify extracted content.
    assert len(documents) == 2

    assert documents[0]["page_content"] == "BHEL company overview."
    assert documents[1]["page_content"] == "BHEL financial performance."

    # Verify metadata.
    assert documents[0]["metadata"]["company"] == "BHEL"
    assert documents[0]["metadata"]["document_type"] == "annual_report"
    assert documents[0]["metadata"]["fiscal_year"] == "FY2025-26"
    assert documents[0]["metadata"]["page"] == 1

    assert documents[1]["metadata"]["page"] == 2


def test_load_pdf_document_file_not_found(tmp_path):
    """Test handling of a missing PDF file."""

    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        load_pdf_document(
            pdf_path=str(pdf_path),
            company="BHEL",
            document_type="annual_report",
            fiscal_year="FY2025-26",
        )


@patch("stock_research.rag.document_loader.PdfReader")
def test_load_pdf_document_without_extractable_text(
    mock_pdf_reader,
    tmp_path,
):
    """Test handling of a PDF without extractable text."""

    # Arrange: Create a temporary PDF path.
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.touch()

    # Simulate a page without extractable text.
    mock_page = MagicMock()
    mock_page.extract_text.return_value = None

    mock_reader_instance = MagicMock()
    mock_reader_instance.pages = [mock_page]

    mock_pdf_reader.return_value = mock_reader_instance

    # Act and assert.
    with pytest.raises(ValueError, match="No extractable text"):
        load_pdf_document(
            pdf_path=str(pdf_path),
            company="BHEL",
            document_type="annual_report",
            fiscal_year="FY2025-26",
        )