import faiss
from flask import json
from flask import json
import numpy as np
import os

class FAISSVectorStore:
    def __init__(self, dimension: int):
        """
        Initialize an empty FAISS index.
        """
        self.dimension = dimension

        # TODO: Create IndexFlatIP
        self.index = faiss.IndexFlatIP(dimension)

        # TODO: Initialize a list to store chunk metadata
        self.chunks = []

    def add_documents(
        self,
        embeddings: np.ndarray,
        chunks: list[dict]
    ):
        """
        Add document embeddings and their corresponding chunks.
        """

        # TODO 1: Validate embedding dimensions
        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimensions do not match the index dimension.")
        # TODO 2: Validate that the number of
        # embeddings equals the number of chunks
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Number of embeddings does not match the number of chunks.")

        # TODO 3: Convert embeddings to float32
        embeddings = embeddings.astype(np.float32)
        # TODO 4: Normalize embeddings
        faiss.normalize_L2(embeddings)
        # TODO 5: Add embeddings to FAISS
        self.index.add(embeddings)
        # TODO 6: Store the corresponding chunks
        self.chunks.extend(chunks)
    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 3
    ) -> list[dict]:
        """
        Return top-k chunks with similarity scores.
        """
        # TODO 1: Validate query dimension
        if query_embedding.shape[0] != self.dimension:
            raise ValueError("Query embedding dimension does not match the index dimension.")
        # TODO 2: Convert query to float32
        query_embedding = query_embedding.astype(np.float32)
        # TODO 3: Reshape query into (1, D)
        query_embedding = query_embedding.reshape(1, -1)
        # TODO 4: Normalize query
        faiss.normalize_L2(query_embedding)

        # TODO 5: Search FAISS
        distances, indices = self.index.search(query_embedding, k)
        # TODO 6: Map result IDs to chunks
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.chunks):
                chunk = self.chunks[idx]
                results.append({
                    "chunk_id": chunk.get("chunk_id", ""),
                    "content" : chunk.get("content", ""),
                    "metadata": chunk.get("metadata", {}),
                    "similarity_score": float(score)
                })
        return results

    def save(self, directory: str):
        """
        Save FAISS index and chunk metadata.
        """

        # TODO: Create the directory if necessary

        os.makedirs(directory, exist_ok=True)

        # TODO: Save FAISS index using faiss.write_index()
        faiss.write_index(self.index, os.path.join(directory, "faiss_index.bin"))
        # TODO: Save chunks to JSON
        with open(os.path.join(directory, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=4)


    @classmethod
    def load(cls, directory: str):
        """
        Load FAISS index and chunk metadata.
        """

        # TODO: Load FAISS index
        index = faiss.read_index(os.path.join(directory, "faiss_index.bin"))
        # TODO: Load chunks from JSON
        with open(os.path.join(directory, "chunks.json"), "r", encoding="utf-8") as f:
            chunks = json.load(f)
        # TODO: Reconstruct the vector store object
        vector_store = cls(dimension=index.d)
        vector_store.index = index
        # TODO: Verify index.ntotal == len(chunks)
        if index.ntotal != len(chunks):
            raise ValueError("Number of vectors in FAISS index does not match number of chunks.")
        vector_store.chunks = chunks
        return vector_store
