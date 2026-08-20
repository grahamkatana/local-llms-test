def chunk_text(text: str, chunk_size: int = 600, overlap: int = 120) -> list[str]:
    chunks = []
    text = " ".join(text.split())
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks
