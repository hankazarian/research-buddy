"""Text chunking for vector indexing."""

from dataclasses import dataclass

from research_buddy.config import config


@dataclass
class Chunk:
    """A chunk of text with position metadata."""

    content: str
    chunk_index: int
    start_char: int
    end_char: int
    token_count_est: int


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """
    Split text into overlapping chunks using recursive character splitting.

    Args:
        text: Text to chunk
        chunk_size: Target chunk size in chars (default from config)
        overlap: Overlap between chunks (default from config)

    Returns:
        List of Chunk objects with position metadata
    """
    chunk_size = chunk_size or config.chunk_size
    overlap = overlap or config.chunk_overlap

    if not text or not text.strip():
        return []

    # Separators in order of preference
    separators = ["\n\n", "\n", ". ", " ", ""]

    chunks = []
    current_pos = 0
    chunk_index = 0

    while current_pos < len(text):
        # Calculate end position
        end_pos = min(current_pos + chunk_size, len(text))

        # If not at the end, try to find a good split point
        if end_pos < len(text):
            split_pos = _find_split_point(text, current_pos, end_pos, separators)
            if split_pos > current_pos:
                end_pos = split_pos

        # Extract chunk
        chunk_text = text[current_pos:end_pos].strip()

        if chunk_text:
            chunks.append(
                Chunk(
                    content=chunk_text,
                    chunk_index=chunk_index,
                    start_char=current_pos,
                    end_char=end_pos,
                    token_count_est=len(chunk_text) // 4,  # Rough estimate
                )
            )
            chunk_index += 1

        # Move forward with overlap
        if end_pos >= len(text):
            break

        current_pos = max(current_pos + 1, end_pos - overlap)

    return chunks


def _find_split_point(
    text: str,
    start: int,
    end: int,
    separators: list[str],
) -> int:
    """Find the best split point near the end position."""
    # Search backwards from end for a separator
    search_start = max(start, end - 200)  # Look back up to 200 chars

    for sep in separators:
        if not sep:
            continue

        # Find last occurrence of separator in range
        pos = text.rfind(sep, search_start, end)
        if pos > start:
            return pos + len(sep)

    # No good split point found, use end
    return end


def merge_small_chunks(
    chunks: list[Chunk],
    min_size: int = 200,
) -> list[Chunk]:
    """Merge very small chunks with their neighbors."""
    if len(chunks) <= 1:
        return chunks

    merged = []
    buffer: Chunk | None = None

    for chunk in chunks:
        if buffer is None:
            buffer = chunk
        elif len(buffer.content) < min_size:
            # Merge with current
            buffer = Chunk(
                content=buffer.content + "\n\n" + chunk.content,
                chunk_index=buffer.chunk_index,
                start_char=buffer.start_char,
                end_char=chunk.end_char,
                token_count_est=buffer.token_count_est + chunk.token_count_est,
            )
        else:
            merged.append(buffer)
            buffer = chunk

    if buffer:
        merged.append(buffer)

    # Renumber indices
    for i, chunk in enumerate(merged):
        chunk.chunk_index = i

    return merged
