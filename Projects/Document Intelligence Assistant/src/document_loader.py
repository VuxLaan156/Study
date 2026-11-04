from pathlib import Path
def load_txt(file_path:str) -> dict:
    """
    Read a text file and return its content and metadata
    Expected output:
    {
        "content": "...",
        "metadata": {
            "source": "...",
            "file_type": ".txt"
        }
    }
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    file_source = Path(file_path).name
    checked_file_type = file_path.suffix
    if checked_file_type != ".txt":
        raise ValueError(f"Invalid file type: {checked_file_type}. Expected a .txt file.")
    read_content = file_path.read_text(encoding='utf-8')
    return {
        "content": read_content,
        "metadata": {
            "source": file_source,
            "file_type": checked_file_type
        }
    }
