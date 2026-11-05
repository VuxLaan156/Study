from src.chunker import chunk_text, create_chunks
from src.document_loader import load_txt
import os
from src.document_loader import load_txt
from src.chunker import create_chunks
from src.embedder import Embedder
from src.retriever import top_k_search
def main():
    file_name = 'sample.txt'
    file_path = os.path.join(os.path.dirname(__file__), 'data', file_name)
    document_data = load_txt(file_path)
    chunks = create_chunks(document_data, chunk_size=500, overlap=100)
    texts = [chunk["content"] for chunk in chunks]
    # 4. Initialize the embedding model
    embedder = Embedder()

    # TODO: Embed document chunks
    embeddings = embedder.embed_document(texts)
    query = "What is machine learning?"

    # TODO: Embed the query
    query_embedding = embedder.embed_query(query)

    # TODO: Retrieve top 3 chunks
    top_k_results = top_k_search(embeddings, query_embedding, k=3)
    # TODO: Print each chunk's ID, score, and content
    for index, score in top_k_results:
        chunk = chunks[index]
        print(f"Chunk ID: {chunk['chunk_id']}, Score: {score:.4f}")
        print(f"Content: {chunk['content']}\n")
if __name__ == "__main__":
    main()