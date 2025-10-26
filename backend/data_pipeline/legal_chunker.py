"""
Legal Document Chunking Strategy
Intelligent chunking that respects legal structure and optimizes for retrieval
"""

from typing import List, Dict, Tuple
from dataclasses import dataclass
import re
import logging

logger = logging.getLogger(__name__)


@dataclass
class ChunkConfig:
    """Configuration for chunking strategy"""

    max_chunk_size: int = 1000  # characters
    min_chunk_size: int = 200
    overlap_size: int = 100
    respect_boundaries: bool = True  # Don't split mid-clause
    include_context: bool = True  # Include article/part headers


class LegalChunker:
    """
    Intelligent chunker for legal documents
    Respects legal structure (Articles > Clauses > Subclauses)
    """

    def __init__(self, config: ChunkConfig = None):
        self.config = config or ChunkConfig()
        self._id_counter = {}  # Track ID usage to ensure uniqueness

    def chunk_article(self, chunk: "LegalChunk") -> List[Dict]:
        """
        Chunk a single article intelligently

        Strategy:
        1. If article < max_size: Keep as one chunk
        2. If article has clauses: Split by clause
        3. If clauses too large: Split by subclause
        4. If still too large: Use sliding window with overlap

        Args:
            chunk: LegalChunk object

        Returns:
            List of chunk dictionaries ready for embedding
        """
        article_text = chunk.text

        # Case 1: Article is small enough
        if len(article_text) <= self.config.max_chunk_size:
            return [self._create_chunk_dict(chunk, article_text, None, None)]

        # Case 2: Split by clauses
        clauses = self._extract_clauses(article_text)

        if clauses:
            return self._chunk_by_clauses(chunk, clauses)

        # Case 3: No clear structure - use sliding window
        logger.warning(
            f"Article {chunk.article_number} has no clear clauses, using sliding window"
        )
        return self._sliding_window_chunk(chunk, article_text)

    def _extract_clauses(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract clauses from article text

        Returns:
            List of (clause_number, clause_text) tuples
        """
        clauses = []

        # Pattern for (1), (2), (3), etc.
        clause_pattern = re.compile(
            r"\((\d+[A-Z]?)\)\s*(.+?)(?=\n\(\d+[A-Z]?\)|$)", re.DOTALL
        )

        for match in clause_pattern.finditer(text):
            clause_num = match.group(1)
            clause_text = match.group(2).strip()
            clauses.append((clause_num, clause_text))

        return clauses

    def _extract_subclauses(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract subclauses from clause text

        Returns:
            List of (subclause_letter, subclause_text) tuples
        """
        subclauses = []

        # Pattern for (a), (b), (c), etc.
        subclause_pattern = re.compile(
            r"\(([a-z])\)\s*(.+?)(?=\n\([a-z]\)|$)", re.DOTALL
        )

        for match in subclause_pattern.finditer(text):
            subclause_letter = match.group(1)
            subclause_text = match.group(2).strip()
            subclauses.append((subclause_letter, subclause_text))

        return subclauses

    def _chunk_by_clauses(
        self, chunk: "LegalChunk", clauses: List[Tuple[str, str]]
    ) -> List[Dict]:
        """Chunk article by clauses"""
        chunks = []

        for clause_num, clause_text in clauses:
            # If clause is small enough, create single chunk
            if len(clause_text) <= self.config.max_chunk_size:
                chunks.append(
                    self._create_chunk_dict(chunk, clause_text, clause_num, None)
                )
            else:
                # Clause is too large, try splitting by subclauses
                subclauses = self._extract_subclauses(clause_text)

                if subclauses:
                    for subclause_letter, subclause_text in subclauses:
                        chunks.append(
                            self._create_chunk_dict(
                                chunk, subclause_text, clause_num, subclause_letter
                            )
                        )
                else:
                    # No subclauses, use sliding window on this clause
                    clause_chunks = self._sliding_window_chunk(
                        chunk, clause_text, clause_num
                    )
                    chunks.extend(clause_chunks)

        return chunks

    def _sliding_window_chunk(
        self, chunk: "LegalChunk", text: str, clause_num: str = None
    ) -> List[Dict]:
        """
        Split text using sliding window with overlap
        Last resort when structure-based splitting fails
        """
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            # Find end position
            end = start + self.config.max_chunk_size

            # If this is not the last chunk, try to break at sentence boundary
            if end < text_length and self.config.respect_boundaries:
                # Look for sentence end within last 20% of chunk
                search_start = end - int(self.config.max_chunk_size * 0.2)
                sentence_end = self._find_sentence_boundary(text, search_start, end)
                if sentence_end:
                    end = sentence_end

            chunk_text = text[start:end].strip()

            if len(chunk_text) >= self.config.min_chunk_size:
                chunks.append(
                    self._create_chunk_dict(chunk, chunk_text, clause_num, None)
                )

            # Move start position with overlap
            start = end - self.config.overlap_size

        return chunks

    def _find_sentence_boundary(self, text: str, start: int, end: int) -> int:
        """Find the nearest sentence boundary in range"""
        # Look for ., !, ? followed by space or newline
        sentence_endings = [".", "!", "?", ";"]

        # Search backwards from end
        for i in range(end - 1, start, -1):
            if text[i] in sentence_endings:
                # Check if followed by space/newline
                if i + 1 < len(text) and (
                    text[i + 1].isspace() or text[i + 1].isupper()
                ):
                    return i + 1

        return None

    def _create_chunk_dict(
        self,
        original_chunk: "LegalChunk",
        text: str,
        clause: str = None,
        subclause: str = None,
    ) -> Dict:
        """
        Create a chunk dictionary with all metadata

        This is what will be stored in vector DB and used for retrieval
        """
        # Build full citation
        citation_parts = [f"Article {original_chunk.article_number}"]
        if clause:
            citation_parts.append(f"({clause})")
        if subclause:
            citation_parts.append(f"({subclause})")

        full_citation = "".join(citation_parts)

        # Build context header (for better retrieval)
        context_parts = []
        if original_chunk.part:
            context_parts.append(
                f"Part {original_chunk.part}: {original_chunk.part_title}"
            )
        context_parts.append(
            f"Article {original_chunk.article_number}: {original_chunk.article_title}"
        )

        context_header = "\n".join(context_parts)

        # Combine context + text if configured
        if self.config.include_context:
            full_text = f"{context_header}\n\n{text}"
        else:
            full_text = text

        # Generate unique ID
        id_parts = [f"art{original_chunk.article_number}"]
        if clause:
            id_parts.append(clause)
        if subclause:
            id_parts.append(subclause)

        base_id = "_".join(id_parts)

        # Ensure uniqueness by adding counter if needed
        if base_id in self._id_counter:
            self._id_counter[base_id] += 1
            chunk_id = f"{base_id}_{self._id_counter[base_id]}"
        else:
            self._id_counter[base_id] = 0
            chunk_id = base_id

        return {
            "id": chunk_id,
            "text": full_text,
            "text_only": text,  # Without context, for display
            "metadata": {
                "article_number": original_chunk.article_number,
                "article_title": original_chunk.article_title,
                "clause": clause,
                "subclause": subclause,
                "part": original_chunk.part,
                "part_title": original_chunk.part_title,
                "full_citation": full_citation,
                "chunk_type": original_chunk.chunk_type,
                "char_count": len(text),
            },
        }

    def chunk_all(self, legal_chunks: List["LegalChunk"]) -> List[Dict]:
        """
        Chunk all articles from parser

        Args:
            legal_chunks: List of LegalChunk objects from parser

        Returns:
            List of chunk dictionaries ready for embedding
        """
        all_chunks = []

        for legal_chunk in legal_chunks:
            try:
                article_chunks = self.chunk_article(legal_chunk)
                all_chunks.extend(article_chunks)
            except Exception as e:
                logger.error(
                    f"Error chunking Article {legal_chunk.article_number}: {e}"
                )
                continue

        logger.info(
            f"Created {len(all_chunks)} chunks from {len(legal_chunks)} articles"
        )
        return all_chunks

    def get_chunk_statistics(self, chunks: List[Dict]) -> Dict:
        """Get statistics about chunked data"""
        if not chunks:
            return {}

        chunk_sizes = [c["metadata"]["char_count"] for c in chunks]

        return {
            "total_chunks": len(chunks),
            "min_size": min(chunk_sizes),
            "max_size": max(chunk_sizes),
            "avg_size": sum(chunk_sizes) / len(chunk_sizes),
            "with_clauses": sum(1 for c in chunks if c["metadata"].get("clause")),
            "with_subclauses": sum(1 for c in chunks if c["metadata"].get("subclause")),
        }


# Example usage
if __name__ == "__main__":
    from dataclasses import dataclass

    @dataclass
    class LegalChunk:
        article_number: str
        clause: str = None
        subclause: str = None
        part: str = None
        part_title: str = None
        article_title: str = ""
        text: str = ""
        full_citation: str = ""
        chunk_type: str = "article"

    # Sample article with clauses
    sample_article = LegalChunk(
        article_number="159",
        part="XIII",
        part_title="AMENDMENT OF CONSTITUTION",
        article_title="Amendment of Constitution",
        text="""(1) Subject to the following provisions of this Article and to Article 161E, this Constitution may be amended by federal law.
(2) A Bill for making any amendment to this Constitution shall not be passed in either House of Parliament unless it has been supported on Second and Third Readings by the votes of not less than two-thirds of the total number of members of that House.
(3) A Bill for making any of the following amendments shall not be passed without the consent of the Conference of Rulers: (a) any amendment of the provisions relating to the Rulers; (b) any amendment of this Article.""",
        chunk_type="article",
    )

    # Configure chunker
    config = ChunkConfig(
        max_chunk_size=500,
        min_chunk_size=100,
        overlap_size=50,
        respect_boundaries=True,
        include_context=True,
    )

    chunker = LegalChunker(config)

    # Chunk the article
    chunks = chunker.chunk_article(sample_article)

    print(f"Created {len(chunks)} chunks from Article {sample_article.article_number}")
    print("\nChunks:")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n--- Chunk {i} ---")
        print(f"ID: {chunk['id']}")
        print(f"Citation: {chunk['metadata']['full_citation']}")
        print(f"Size: {chunk['metadata']['char_count']} chars")
        print(f"Text preview: {chunk['text_only'][:100]}...")

    # Get statistics
    stats = chunker.get_chunk_statistics(chunks)
    print(f"\n\nStatistics:")
    for key, value in stats.items():
        print(f"{key}: {value}")
