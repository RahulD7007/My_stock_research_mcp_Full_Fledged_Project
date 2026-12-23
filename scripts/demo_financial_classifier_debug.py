
from pathlib import Path

import pdfplumber


pdf_path = Path(
    "data/raw/BHEL/Annual_Report2025-26.pdf"
)

# Physical PDF page numbers to investigate.
selected_pages = [
    22, 55, 59, 68, 77, 80, 82, 88,
    296, 326, 335,
]

statement_headings = [
    "balance sheet",
    "statement of profit and loss",
    "cash flow statement",
    "statement of changes in equity",
]

with pdfplumber.open(pdf_path) as pdf:

    for page_number in selected_pages:

        page = pdf.pages[page_number - 1]
        extracted_text = page.extract_text()

        print("\n" + "=" * 75)
        print("PHYSICAL PDF PAGE:", page_number)
        print("=" * 75)

        if not extracted_text:
            print("No extractable text")
            continue

        lines = [
            line.strip()
            for line in extracted_text.split("\n")
            if line.strip()
        ]

        # Inspect the first 15 lines.
        first_lines = " ".join(lines[:15]).lower()

        # Identify which statement heading matched.
        matched_headings = [
            heading
            for heading in statement_headings
            if heading in first_lines
        ]

        # Inspect explicit reporting scope markers.
        scope_markers = [
            line
            for line in lines[:15]
            if "financial statements" in line.lower()
        ]

        print("\nFIRST 15 LINES:")

        for line_number, line in enumerate(lines[:15], start=1):
            print(f"{line_number}. {line}")

        print("\nMATCHED STATEMENT HEADINGS:")
        print(matched_headings)

        print("\nREPORTING SCOPE MARKERS:")
        print(scope_markers)

        print("\nVALUE CREATION MODEL PRESENT:")
        print("value creation model" in extracted_text.lower())
