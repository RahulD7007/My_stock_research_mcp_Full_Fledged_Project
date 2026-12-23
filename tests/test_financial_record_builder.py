
from stock_research.rag.financial_record_builder import (
    build_financial_records,
    determine_record_type,
    normalize_financial_unit,
)


def test_normalize_financial_unit():
    """
    Verify recognized financial units are normalized.
    """

    assert normalize_financial_unit("%") == "PERCENTAGE"
    assert normalize_financial_unit("Ratio") == "RATIO"
    assert normalize_financial_unit("Days") == "DAYS"
    assert normalize_financial_unit("Times") == "TIMES"

    # Unknown units must not be guessed.
    assert normalize_financial_unit("I in crore") == "NOT_SPECIFIED"


def test_determine_record_type():
    """
    Verify financial record types are identified correctly.
    """

    assert (
        determine_record_type("Segment Revenue From Operations")
        == "segment_table"
    )

    assert (
        determine_record_type("Balance Sheet Ratios")
        == "financial_ratio"
    )

    assert (
        determine_record_type("Balance Sheet")
        == "financial_table"
    )


def test_build_financial_records():
    """
    Verify normalized rows become validated financial records.
    """

    normalized_rows = [
        {
            "section": "Balance Sheet Ratios",
            "subsection": None,
            "metric": "Current ratio",
            "unit": "Ratio",
            "values": {
                "2025-26": "1.59",
                "2024-25": "1.51",
            },
        },
        {
            "section": "Segment Revenue From Operations",
            "subsection": None,
            "metric": "Power Segment",
            "unit": "I in crore",
            "values": {
                "2025-26": "25407",
                "2024-25": "20937",
            },
        },
    ]

    records = build_financial_records(
        normalized_rows=normalized_rows,
        company="BHEL",
        fiscal_year="2025-26",
        source="Annual_Report2025-26.pdf",
        page=333,
        table_id="BHEL_AR_2025_26_PAGE_333_TABLE_1",
    )

    assert len(records) == 2

    # Verify current ratio record.
    ratio_record = records[0]

    assert ratio_record["metric"] == "Current ratio"
    assert ratio_record["unit_raw"] == "Ratio"
    assert ratio_record["unit_normalized"] == "RATIO"
    assert ratio_record["record_type"] == "financial_ratio"
    assert ratio_record["reporting_scope"] == "not_identified"
    assert ratio_record["scope_inference"] == "unknown"
    assert ratio_record["scope_evidence"] is None

    # Verify segment revenue record.
    segment_record = records[1]

    assert segment_record["metric"] == "Power Segment"
    assert segment_record["unit_raw"] == "I in crore"
    assert segment_record["unit_normalized"] == "NOT_SPECIFIED"
    assert segment_record["record_type"] == "segment_table"
    assert segment_record["reporting_scope"] == "not_identified"
    assert segment_record["scope_inference"] == "probable_consolidated"

    assert "page 326" in segment_record["scope_evidence"]


def test_build_financial_records_preserves_financial_values():
    """
    Verify that financial values are preserved without modification.
    """

    normalized_rows = [
        {
            "section": "Balance Sheet Ratios",
            "subsection": None,
            "metric": "Current ratio",
            "unit": "Ratio",
            "values": {
                "2025-26": "1.59",
                "2024-25": "1.51",
            },
        }
    ]

    records = build_financial_records(
        normalized_rows=normalized_rows,
        company="BHEL",
        fiscal_year="2025-26",
        source="Annual_Report2025-26.pdf",
        page=333,
        table_id="BHEL_TABLE_1",
    )

    assert records[0]["values"] == {
        "2025-26": "1.59",
        "2024-25": "1.51",
    }
