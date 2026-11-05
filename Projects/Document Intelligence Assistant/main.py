from src.chunker import chunk_text, create_chunks
from src.document_loader import load_txt
import os
from src.document_loader import load_txt
from src.chunker import create_chunks
from src.embedder import Embedder
from src.retriever import top_k_search
from src.vector_store import FAISSVectorStore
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
    vector_store.load("vector_store")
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
if __name__ == "__main__":
    main()