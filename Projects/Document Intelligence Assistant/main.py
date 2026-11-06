import os
from src.document_loader import load_txt
from src.chunker import create_chunks
from src.embedder import Embedder
from src.vector_store import FAISSVectorStore

from src.llm import LLM
from src.rag_pipeline import RAGPipeline

def main():
    file_name = 'sample.txt'
    file_path = os.path.join(os.path.dirname(__file__), 'data', file_name)
    document_data = load_txt(file_path)
    chunks = create_chunks(document_data, chunk_size=500, overlap=100)
    texts = [chunk["content"] for chunk in chunks]
    # 4. Initialize the embedding model
     # 4. Initialize embedding model
    embedder = Embedder()
    # TODO: Generate document embeddings
    embeddings = embedder.embed_document(texts)
    # TODO: Determine embedding dimension
    dimension = embeddings.shape[1]
    # TODO: Initialize FAISSVectorStore
    vector_store = FAISSVectorStore(dimension=dimension)
    # TODO: Add embeddings and chunks
    vector_store.add_documents(embeddings, chunks)

    # TODO: Save index
    vector_store.save("vector_store")
    # TODO: Reload index    
    vector_store = FAISSVectorStore.load("vector_store")
    query = "What is machine learning?"

    # TODO: Generate query embedding
    query_embedding = embedder.embed_query(query)
    # TODO: Search for top 3 chunks
    top_k_results = vector_store.search(query_embedding, k=3)
    # TODO: Print chunk IDs, scores, content, and source
    for result in top_k_results:
        print(f"Chunk ID: {result['chunk_id']}, Score: {result['similarity_score']}")
        print(f"Content: {result['content']}")
        print(f"Source: {result['metadata'].get('source', 'Unknown')}")
        print("-" * 50)
    
    llm = LLM(model_name="qwen2.5:3b")

    # Initialize RAG pipeline
    rag = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm=llm
    )

    # Interactive chatbot
    print("RAG Chatbot Ready!")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        result = rag.ask(question, k=3)

        print(f"\nAssistant: {result['answer']}")

        print("\nRetrieved sources:")
        for source in result["sources"]:
            print(
                f"[{source['source_id']}] "
                f"{source['source']} "
                f"(score: {source['score']:.4f})"
            )

if __name__ == "__main__":
    main()
