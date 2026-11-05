import numpy as np

def cosine_similarity(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """
    Calculate cosine similarity between two 1D vectors.
    """

    # TODO 1: Calculate the dot product.
    dot_product = np.dot(a, b)
    # TODO 2: Calculate the L2 norm of each vector.
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    # TODO 3: Handle zero vectors safely.
    if norm_a == 0 or norm_b == 0:
        return 0.0

    # TODO 4: Return cosine similarity.
    return dot_product / (norm_a * norm_b)
def cosine_similarity_matrix(
    A: np.ndarray,
    B: np.ndarray
) -> np.ndarray:
    """
    Calculate cosine similarity between a query
    and all document embeddings.

    embeddings shape: (N, D)
    query_embedding shape: (D,)

    Return shape: (N,)
    """
    # TODO 1: Calculate row-wise norms.
    norms_A = np.linalg.norm(A, axis=1, keepdims=True)
    norms_B = np.linalg.norm(B)
    norms_A = np.where(norms_A == 0, 1, norms_A)
    norms_B = norms_B if norms_B != 0 else 1    
    # TODO 2: Normalize document embeddings.
    normalized_embeddings = A / norms_A
    # TODO 3: Normalize the query embedding.
    normalized_query = B / norms_B
    # TODO 4: Use matrix multiplication.
    return normalized_embeddings @ normalized_query

def top_k_search(
    embeddings: np.ndarray,
    query_embedding: np.ndarray,
    k: int = 3
) -> list[tuple[int, float]]:
    """
    Return the top-k document indices and similarity scores.

    Expected:
        [
            (index, similarity_score),
            ...
        ]
    """
    if embeddings.size == 0 or query_embedding is None:
        raise ValueError("Embeddings and query_embedding must not be empty.")
    if embeddings.ndim != 2 or query_embedding.ndim != 1:
        raise ValueError("Embeddings must be 2D and query_embedding must be 1D.")
    number_of_chunks = embeddings.shape[0]
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError("Embedding dimensions do not match.")
    if k > number_of_chunks:
        return top_k_search(embeddings, query_embedding, k=number_of_chunks)
    # TODO 1: Calculate similarity scores.
    similarity_scores = cosine_similarity_matrix(
        embeddings,
        query_embedding
    )
    # TODO 2: Sort indices by descending similarity.
    sorted_indices = np.argsort(similarity_scores)[::-1]
    # TODO 3: Select the first k indices.
    if k > len(sorted_indices):
        top_k_indices = sorted_indices[:len(sorted_indices)]
    else:
        top_k_indices = sorted_indices[:k]
    # TODO 4: Return (index, score) tuples.
    return [
        (int(index), float(similarity_scores[index]))
        for index in top_k_indices
    ]
