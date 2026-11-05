from sentence_transformers import SentenceTransformer
import numpy as np
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def embed_document(self, texts: list[str]) -> np.ndarray:
        """
        Convert a list of document chunks into embeddings.

        Expected shape:
            (number_of_chunks, embedding_dimension)
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings
    def embed_query(self, query: str) -> np.ndarray:
        """
        Convert a query string into an 1D vector.

        Expected shape:
            (embedding_dimension,)
        """
        embedding = self.model.encode(query, convert_to_numpy=True)
        return embedding
