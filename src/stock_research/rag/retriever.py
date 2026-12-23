
from typing import Any

from stock_research.rag.embeddings import embed_query
from stock_research.rag.vector_store import get_chroma_collection


def retrieve_documents(
    query: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant document chunks from ChromaDB.

    Args:
        query: User's question.
        top_k: Number of relevant chunks to retrieve.

    Returns:
        A list containing retrieved text, metadata and distance.
        Returns an empty list when the collection has no records.
    """

    # Step 1: Validate the user query.
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Step 2: Connect to the ChromaDB collection.
    collection = get_chroma_collection()

    # Step 3: Check whether the collection contains records.
    total_records = collection.count()

    if total_records == 0:
        return []

    # Step 4: Convert the question into an embedding.
    query_embedding = embed_query(query)

    # Step 5: Search for the most similar document chunks.
    search_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_records),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    # Step 6: Prepare the retrieved results.
    retrieved_documents = []

    for index in range(len(search_results["documents"][0])):

        result = {
            "content": search_results["documents"][0][index],
            "metadata": search_results["metadatas"][0][index],
            "distance": search_results["distances"][0][index],
        }

        retrieved_documents.append(result)

    return retrieved_documents
