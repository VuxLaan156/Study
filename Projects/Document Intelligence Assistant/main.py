from src.chunker import chunk_text, create_chunks
from src.document_loader import load_txt
import os

def main():
    file_name = 'sample.txt'
    file_path = os.path.join(os.path.dirname(__file__), 'data', file_name)
    document_data = load_txt(file_path)
    chunks = create_chunks(document_data, chunk_size=500, overlap=100)
    print(f"Chunk size: {chunk_text.__defaults__[0]}")
    print(f"Number of chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks):
        print(f"Chunk {i + 1}: {chunk}")
if __name__ == "__main__":
    main()