from unittest.mock import MagicMock, patch

import pytest

from stock_research.rag.vector_store import (
    get_collection_count,
    store_documents,
)


def test_store_documents_rejects_mismatched_counts():
    """
    Verify that chunks and embeddings must have matching counts.
    """

    chunks = [
        {
            "page_content": "BHEL manufactures power equipment.",
            "metadata": {},
        }
    ]

    embeddings = []

    with pytest.raises(
        ValueError,
        match="Number of chunks and embeddings must match",
    ):
        store_documents(chunks, embeddings)


def test_store_documents_rejects_empty_chunks():
    """
    Verify that empty document chunks are rejected.
    """

    with pytest.raises(
        ValueError,
        match="No document chunks supplied",
    ):
        store_documents([], [])


def test_store_documents_upserts_records():
    """
    Verify that document records are correctly sent to ChromaDB.
    """

    mock_collection = MagicMock()
    mock_collection.count.return_value = 2

    chunks = [
        {
            "page_content": "BHEL manufactures power equipment.",
            "metadata": {
                "company": "BHEL",
                "fiscal_year": "FY2025-26",
                "source": "annual_report.pdf",
                "page": 10,
                "chunk_index": 0,
            },
        },
        {
            "page_content": "BHEL operates in the industrial sector.",
            "metadata": {
                "company": "BHEL",
                "fiscal_year": "FY2025-26",
                "source": "annual_report.pdf",
                "page": 10,
                "chunk_index": 1,
            },
        },
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    with patch(
        "stock_research.rag.vector_store.get_chroma_collection",
        return_value=mock_collection,
    ):

        result = store_documents(chunks, embeddings)

    assert result == 2

    mock_collection.upsert.assert_called_once_with(
        ids=[
            "BHEL_FY2025-26_annual_report.pdf_page10_chunk0",
            "BHEL_FY2025-26_annual_report.pdf_page10_chunk1",
        ],
        documents=[
            "BHEL manufactures power equipment.",
            "BHEL operates in the industrial sector.",
        ],
        embeddings=embeddings,
        metadatas=[
            chunks[0]["metadata"],
            chunks[1]["metadata"],
        ],
    )


def test_store_documents_processes_batches():
    """
    Verify that 101 records are inserted in two batches.

    The first batch should contain 100 records.
    The second batch should contain 1 record.
    """

    mock_collection = MagicMock()
    mock_collection.count.return_value = 101

    chunks = []

    embeddings = []

    for index in range(101):

        chunks.append(
            {
                "page_content": f"BHEL document chunk {index}",
                "metadata": {
                    "company": "BHEL",
                    "fiscal_year": "FY2025-26",
                    "source": "annual_report.pdf",
                    "page": 10,
                    "chunk_index": index,
                },
            }
        )

        embeddings.append([0.1, 0.2, 0.3])

    with patch(
        "stock_research.rag.vector_store.get_chroma_collection",
        return_value=mock_collection,
    ):

        result = store_documents(chunks, embeddings)

    assert result == 101

    # Verify that two batches were inserted.
    assert mock_collection.upsert.call_count == 2

    first_batch = mock_collection.upsert.call_args_list[0].kwargs
    second_batch = mock_collection.upsert.call_args_list[1].kwargs

    assert len(first_batch["ids"]) == 100
    assert len(second_batch["ids"]) == 1
    # Verify that records are divided between batches in the correct order.
    assert first_batch["ids"][0].endswith("chunk0")
    assert first_batch["ids"][-1].endswith("chunk99")
    assert second_batch["ids"][0].endswith("chunk100")


def test_get_collection_count_returns_database_count():
    """
    Verify that the collection count is returned correctly.
    """

    mock_collection = MagicMock()
    mock_collection.count.return_value = 25

    with patch(
        "stock_research.rag.vector_store.get_chroma_collection",
        return_value=mock_collection,
    ):

        result = get_collection_count()

    assert result == 25

    mock_collection.count.assert_called_once()