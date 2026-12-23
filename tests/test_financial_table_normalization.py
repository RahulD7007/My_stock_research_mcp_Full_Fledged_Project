
from unittest.mock import MagicMock, patch

import pytest

from stock_research.rag.financial_table_normalizer import (
    normalize_financial_table,
)


@pytest.fixture
def mock_pdf():
    """
    Create a mock PDF containing one page and one financial table.

    This avoids requiring the actual BHEL annual report.
    """

    mock_page = MagicMock()

    mock_page.extract_tables.return_value = [
        [
            [
                "",
                "",
                "",
                "2025-26",
                "2024-25",
                "2023-24",
                "2022-23",
                "2021-22",
            ],
            [
                "XIII",
                "Balance Sheet Ratios",
                "",
                "",
                "",
                "",
                "",
                "",
            ],
            [
                "",
                "Current ratio",
                "Ratio",
                "1.59",
                "1.51",
                "1.37",
                "1.24",
                "1.30",
            ],
        ]
    ]

    mock_pdf_file = MagicMock()
    mock_pdf_file.__enter__.return_value = mock_pdf_file
    mock_pdf_file.pages = [mock_page]

    return mock_pdf_file


def test_normalize_financial_table_extracts_records(
    tmp_path,
    mock_pdf,
):
    """
    Verify that financial rows are extracted and normalized.
    """

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    with patch(
        "stock_research.rag.financial_table_normalizer.pdfplumber.open",
        return_value=mock_pdf,
    ):

        records = normalize_financial_table(
            pdf_path=pdf_path,
            target_page=1,
        )

    assert len(records) == 1

    assert records[0]["section"] == "Balance Sheet Ratios"
    assert records[0]["metric"] == "Current ratio"
    assert records[0]["unit"] == "Ratio"

    assert records[0]["values"]["2025-26"] == "1.59"
    assert records[0]["values"]["2024-25"] == "1.51"


def test_normalize_financial_table_rejects_missing_pdf(
    tmp_path,
):
    """
    Verify that a missing PDF raises FileNotFoundError.
    """

    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(
        FileNotFoundError,
        match="PDF file not found",
    ):

        normalize_financial_table(
            pdf_path=pdf_path,
            target_page=1,
        )


def test_normalize_financial_table_rejects_invalid_page(
    tmp_path,
):
    """
    Verify that page numbers below one are rejected.
    """

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    with pytest.raises(
        ValueError,
        match="Target page must be a positive integer",
    ):

        normalize_financial_table(
            pdf_path=pdf_path,
            target_page=0,
        )


def test_normalize_financial_table_rejects_nonexistent_page(
    tmp_path,
    mock_pdf,
):
    """
    Verify that requesting a page beyond the PDF length fails.
    """

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    with patch(
        "stock_research.rag.financial_table_normalizer.pdfplumber.open",
        return_value=mock_pdf,
    ):

        with pytest.raises(
            ValueError,
            match="Page 2 does not exist",
        ):

            normalize_financial_table(
                pdf_path=pdf_path,
                target_page=2,
            )


def test_normalize_financial_table_rejects_missing_tables(
    tmp_path,
    mock_pdf,
):
    """
    Verify that a page without tables raises ValueError.
    """

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    mock_pdf.pages[0].extract_tables.return_value = []

    with patch(
        "stock_research.rag.financial_table_normalizer.pdfplumber.open",
        return_value=mock_pdf,
    ):

        with pytest.raises(
            ValueError,
            match="No tables found",
        ):

            normalize_financial_table(
                pdf_path=pdf_path,
                target_page=1,
            )


def test_normalize_financial_table_preserves_nonempty_values(
    tmp_path,
    mock_pdf,
):
    """
    Verify that empty financial-year values are excluded.
    """

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    mock_pdf.pages[0].extract_tables.return_value[0][2] = [
        "",
        "Current ratio",
        "Ratio",
        "1.59",
        None,
        "1.37",
        "",
        "1.30",
    ]

    with patch(
        "stock_research.rag.financial_table_normalizer.pdfplumber.open",
        return_value=mock_pdf,
    ):

        records = normalize_financial_table(
            pdf_path=pdf_path,
            target_page=1,
        )

    assert records[0]["values"] == {
        "2025-26": "1.59",
        "2023-24": "1.37",
        "2021-22": "1.30",
    }
