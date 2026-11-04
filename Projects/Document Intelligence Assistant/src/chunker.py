from pathlib import Path
def chunk_text(
        text: str,
        chunk_size: int = 500,
        overlap: int = 100
) -> list[str]:
    """
    Split text into overlapping character chunks.
    Example:
        text = "ABCDEFGHIJ"
        chunk_size = 4
        overlap = 1

    Expected:
        ["ABCD", "DEFG", "GHIJ"]
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size.")
    step_size = chunk_size - overlap
    chunks = []
    for i in range(0, len(text), step_size):
        if i + chunk_size > len(text):
            chunk = text[i:]
        else:
            chunk = text[i:i + chunk_size]
        if chunk:
            chunks.append(chunk)
    return chunks
def create_chunks(
        document: dict,
        chunk_size: int = 500,
        overlap: int = 100
) -> list[dict]:
    """
    Create overlapping character chunks from a document.
    Expected:
     [
    {
        "chunk_id": "sample_0",
        "content": "Chunk 1 text...",
        "metadata": {
            "source": "sample.txt",
            "chunk_index": 0
        }
    },
    {
        "chunk_id": "sample_1",
        "content": "Chunk 2 text...",
        "metadata": {
            "source": "sample.txt",
            "chunk_index": 1
        }
    }
    """
    chunks = chunk_text(document.get('content', ''), chunk_size, overlap)
    source = document.get("metadata", {}).get("source", "unknown")
    document_name = Path(source).stem
    return [
        {
            "chunk_id": f"{document_name}_{i}",
            "content": chunk,
            "metadata": {
                **document.get("metadata", {}),
                "chunk_index": i
            }
        }
        for i, chunk in enumerate(chunks)
    ]