from stock_research.rag.chunker import create_document_chunks


def test_chunker_returns_empty_list_for_empty_documents():
    """
    Verify that empty input returns an empty list.
    """

    documents = []

    chunks = create_document_chunks(documents)

    assert chunks == []


def test_chunker_splits_document_and_preserves_metadata():
    """
    Verify that document text is split and original metadata is preserved.
    """

    documents = [
        {
            "page_content": "A" * 6000,
            "metadata": {
                "company": "BHEL",
                "fiscal_year": "FY2025-26",
                "page": 10,
            },
        }
    ]

    chunks = create_document_chunks(documents)

    # The long text should produce multiple chunks.
    assert len(chunks) > 1

    # Every chunk should contain text and metadata.
    for chunk in chunks:
        assert "page_content" in chunk
        assert "metadata" in chunk

        # Original metadata should be preserved.
        assert chunk["metadata"]["company"] == "BHEL"
        assert chunk["metadata"]["fiscal_year"] == "FY2025-26"
        assert chunk["metadata"]["page"] == 10

        # Each chunk should have a chunk index.
        assert "chunk_index" in chunk["metadata"]

        # Each chunk should respect the configured size.
        assert len(chunk["page_content"]) <= 2500


def test_chunker_assigns_sequential_chunk_indexes():
    """
    Verify that chunk indexes start at zero and increase sequentially.
    """

    documents = [
        {
            "page_content": "A" * 6000,
            "metadata": {
                "company": "BHEL",
                "page": 10,
            },
        }
    ]

    chunks = create_document_chunks(documents)

    actual_indexes = [
        chunk["metadata"]["chunk_index"]
        for chunk in chunks
    ]

    expected_indexes = list(range(len(chunks)))

    assert actual_indexes == expected_indexes


def test_chunker_does_not_modify_original_metadata():
    """
    Verify that adding chunk_index does not modify original metadata.
    """

    original_metadata = {
        "company": "BHEL",
        "page": 10,
    }

    documents = [
        {
            "page_content": "BHEL annual report information.",
            "metadata": original_metadata,
        }
    ]

    create_document_chunks(documents)

    # Original metadata should remain unchanged.
    assert original_metadata == {
        "company": "BHEL",
        "page": 10,
    }

    assert "chunk_index" not in original_metadata
