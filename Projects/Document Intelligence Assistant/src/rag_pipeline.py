from src.embedder import Embedder
from src.vector_store import FAISSVectorStore
from src.prompt_builder import (
    format_context,
    build_prompt,
    SYSTEM_PROMPT
)
from src.llm import LLM


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: FAISSVectorStore,
        llm: LLM
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = llm

    def ask(self, question: str, k: int = 3) -> dict:
        """
        Retrieve relevant chunks and generate an answer.
        """
        if not question.strip():
            raise ValueError("Question must not be empty.")

        if k <= 0:
            raise ValueError("k must be positive.")

        # Step 1: Convert the question into an embedding
        query_embedding = self.embedder.embed_query(question)

        # Step 2: Retrieve relevant document chunks
        retrieved_chunks = self.vector_store.search(
            query_embedding,
            k=k
        )

        # Step 3: Handle empty retrieval
        if not retrieved_chunks:
            return {
                "question": question,
                "answer": "No supporting documents were found.",
                "sources": []
            }

        # Step 4: Format retrieved chunks
        context = format_context(retrieved_chunks)

        # Step 5: Construct the LLM prompt
        user_prompt = build_prompt(question, context)

        # Step 6: Generate an answer
        answer = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt
        )

        # Step 7: Prepare source metadata
        sources = [
            {
                "source_id": f"Source {i}",
                "chunk_id": chunk.get("chunk_id"),
                "source": chunk.get("metadata", {}).get("source"),
                "score": float(chunk.get("similarity_score", 0.0))
            }
            for i, chunk in enumerate(retrieved_chunks, start=1)
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }
