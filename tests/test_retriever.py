
from unittest.mock import MagicMock, patch

from stock_research.rag.retriever import retrieve_documents


@patch("stock_research.rag.retriever.embed_query")
@patch("stock_research.rag.retriever.get_chroma_collection")
def test_retriever_returns_empty_list_when_collection_is_empty(
    mock_get_collection,
    mock_embed_query,
):
    """
    Verify that the retriever returns an empty list
    when the ChromaDB collection has no records.
    """

    # Arrange: Create an empty mock collection.
    mock_collection = MagicMock()
    mock_collection.count.return_value = 0

    mock_get_collection.return_value = mock_collection

    # Act: Execute document retrieval.
    results = retrieve_documents(
        query="What were BHEL's major achievements?"
    )

    # Assert: Verify the expected behavior.
    assert results == []

    # Embedding should not be generated for an empty collection.
    mock_embed_query.assert_not_called()

    # ChromaDB query should not be executed.
    mock_collection.query.assert_not_called()


@patch("stock_research.rag.retriever.embed_query")
@patch("stock_research.rag.retriever.get_chroma_collection")
def test_retriever_returns_documents_when_collection_has_records(
    mock_get_collection,
    mock_embed_query,
):
    """
    Verify that the retriever returns documents
    when the ChromaDB collection contains records.
    """

    # Arrange: Create a mock collection with five records.
    mock_collection = MagicMock()
    mock_collection.count.return_value = 5

    mock_get_collection.return_value = mock_collection

    # Provide a sample query embedding.
    mock_embed_query.return_value = [0.1, 0.2, 0.3]

    # Simulate the ChromaDB search response.
    mock_collection.query.return_value = {
        "documents": [
            ["BHEL achieved strong growth during FY2025-26."]
        ],
        "metadatas": [
            [
                {
                    "company": "BHEL",
                    "fiscal_year": "FY2025-26",
                    "page": 45,
                }
            ]
        ],
        "distances": [[0.25]],
    }

    # Act: Execute document retrieval.
    results = retrieve_documents(
        query="What were BHEL's major achievements?",
        top_k=5,
    )

    # Assert: Verify the retrieved document.
    assert len(results) == 1

    assert results[0]["content"] == (
        "BHEL achieved strong growth during FY2025-26."
    )

    assert results[0]["metadata"]["company"] == "BHEL"
    assert results[0]["distance"] == 0.25

    # Verify that the embedding and database search were used.
    mock_embed_query.assert_called_once()

    # Verify the exact ChromaDB query arguments.
    mock_collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2, 0.3]],
        n_results=5,
        include=["documents", "metadatas", "distances"],
)
