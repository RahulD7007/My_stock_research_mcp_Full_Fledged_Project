
from unittest.mock import MagicMock, patch

from stock_research.rag import embeddings

def test_load_embedding_model_loads_model_once():
    """
    Verify that the embedding model is loaded only once.
    """

    # Reset the global model before testing.
    embeddings.embedding_model = None

    with patch(
        "stock_research.rag.embeddings.SentenceTransformer"
    ) as mock_sentence_transformer:

        # First call should load the model.
        first_model = embeddings.load_embedding_model()

        # Second call should reuse the loaded model.
        second_model = embeddings.load_embedding_model()

        assert first_model is second_model

        # SentenceTransformer should be called only once.
        mock_sentence_transformer.assert_called_once_with(
            embeddings.MODEL_NAME,
            device="cpu",
        )

    # Reset global state after the test.
    embeddings.embedding_model = None


def test_embed_documents_returns_embeddings():
    """
    Verify document embedding generation.
    """

    mock_model = MagicMock()

    mock_model.encode.return_value = MagicMock(
        tolist=lambda: [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    )

    with patch(
        "stock_research.rag.embeddings.load_embedding_model",
        return_value=mock_model,
    ):

        texts = [
            "BHEL manufactures power equipment.",
            "BHEL operates in the industrial sector.",
        ]

        result = embeddings.embed_documents(texts)

        assert len(result) == 2
        assert len(result[0]) == 3
        assert len(result[1]) == 3

        mock_model.encode.assert_called_once_with(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )


def test_embed_query_adds_instruction_prefix():
    """
    Verify that the BGE query instruction is added.
    """

    mock_model = MagicMock()

    mock_model.encode.return_value = MagicMock(
        tolist=lambda: [0.1, 0.2, 0.3]
    )

    query = "What are BHEL's major business segments?"

    with patch(
        "stock_research.rag.embeddings.load_embedding_model",
        return_value=mock_model,
    ):

        result = embeddings.embed_query(query)

        expected_query = (
            "Represent this sentence for searching relevant passages: "
            + query
        )

        mock_model.encode.assert_called_once_with(
            expected_query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        assert len(result) == 3


def test_embedding_model_uses_cpu():
    """
    Verify that the model is configured to use CPU.
    """

    embeddings.embedding_model = None

    with patch(
        "stock_research.rag.embeddings.SentenceTransformer"
    ) as mock_sentence_transformer:

        embeddings.load_embedding_model()

        mock_sentence_transformer.assert_called_once_with(
            embeddings.MODEL_NAME,
            device="cpu",
        )

    embeddings.embedding_model = None
