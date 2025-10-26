"""
Federal Constitution Data Extraction Pipeline
Parses Malaysian Federal Constitution and prepares it for RAG system
"""

import re
import json
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from pypdf import PdfReader
from bs4 import BeautifulSoup
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LegalChunk:
    """Represents a chunk of legal text with metadata"""

    article_number: str
    clause: Optional[str] = None
    subclause: Optional[str] = None
    part: Optional[str] = None
    part_title: Optional[str] = None
    article_title: str = ""
    text: str = ""
    full_citation: str = ""
    chunk_type: str = "article"  # article, schedule, preamble

    def to_dict(self) -> Dict:
        return asdict(self)


class FederalConstitutionParser:
    """Parser for Malaysian Federal Constitution"""

    def __init__(self):
        self.chunks: List[LegalChunk] = []
        self.current_part = None
        self.current_part_title = None

        # Regex patterns for Malaysian FC structure
        self.patterns = {
            "part": re.compile(r"^PART\s+([IVX]+)\s*[–-]\s*(.+)$", re.IGNORECASE),
            "article": re.compile(
                r"^Article\s+(\d+[A-Z]?)\.\s*(.+?)(?=\n|$)", re.IGNORECASE | re.DOTALL
            ),
            "clause": re.compile(r"^\((\d+[A-Z]?)\)\s+(.+)", re.MULTILINE),
            "subclause": re.compile(r"^\(([a-z]+)\)\s+(.+)", re.MULTILINE),
            "schedule": re.compile(r"^SCHEDULE\s+(\d+|[IVX]+)", re.IGNORECASE),
        }

    def parse_pdf(self, pdf_path: str) -> List[LegalChunk]:
        """
        Parse Federal Constitution from PDF

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of LegalChunk objects
        """
        logger.info(f"Parsing PDF: {pdf_path}")

        try:
            reader = PdfReader(pdf_path)
            full_text = ""

            # Extract text from all pages
            for page in reader.pages:
                full_text += page.extract_text() + "\n\n"

            # Process the extracted text
            self.chunks = self._process_text(full_text)

            logger.info(f"Successfully parsed {len(self.chunks)} chunks")
            return self.chunks

        except Exception as e:
            logger.error(f"Error parsing PDF: {e}")
            raise

    def parse_html(self, html_path: str) -> List[LegalChunk]:
        """
        Parse Federal Constitution from HTML

        Args:
            html_path: Path to the HTML file

        Returns:
            List of LegalChunk objects
        """
        logger.info(f"Parsing HTML: {html_path}")

        try:
            with open(html_path, "r", encoding="utf-8") as f:
                soup = BeautifulSoup(f, "html.parser")

            # Extract text while preserving structure
            # This will need customization based on actual HTML structure
            full_text = soup.get_text(separator="\n")

            self.chunks = self._process_text(full_text)

            logger.info(f"Successfully parsed {len(self.chunks)} chunks")
            return self.chunks

        except Exception as e:
            logger.error(f"Error parsing HTML: {e}")
            raise

    def _process_text(self, text: str) -> List[LegalChunk]:
        """
        Process raw text and create structured chunks

        Args:
            text: Raw text from PDF/HTML

        Returns:
            List of LegalChunk objects
        """
        chunks = []
        lines = text.split("\n")

        current_article = None
        current_article_title = ""
        current_text_buffer = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check for PART header
            part_match = self.patterns["part"].match(line)
            if part_match:
                self.current_part = part_match.group(1)
                self.current_part_title = part_match.group(2).strip()
                logger.info(
                    f"Found Part {self.current_part}: {self.current_part_title}"
                )
                continue

            # Check for Article header
            article_match = self.patterns["article"].match(line)
            if article_match:
                # Save previous article if exists
                if current_article and current_text_buffer:
                    chunks.append(
                        self._create_chunk(
                            current_article,
                            current_article_title,
                            "\n".join(current_text_buffer),
                        )
                    )

                # Start new article
                current_article = article_match.group(1)
                current_article_title = article_match.group(2).strip()
                current_text_buffer = []
                logger.debug(
                    f"Found Article {current_article}: {current_article_title}"
                )
                continue

            # Accumulate text for current article
            if current_article:
                current_text_buffer.append(line)

        # Don't forget the last article
        if current_article and current_text_buffer:
            chunks.append(
                self._create_chunk(
                    current_article,
                    current_article_title,
                    "\n".join(current_text_buffer),
                )
            )

        return chunks

    def _create_chunk(self, article_num: str, title: str, text: str) -> LegalChunk:
        """
        Create a LegalChunk with proper metadata

        Args:
            article_num: Article number
            title: Article title
            text: Article text content

        Returns:
            LegalChunk object
        """
        # Further split by clauses if text is very long
        clauses = self._split_into_clauses(text)

        if len(clauses) > 1:
            # Create separate chunks for each clause
            # For now, we'll keep it simple and return main chunk
            # You can extend this to create multiple chunks per article
            pass

        chunk = LegalChunk(
            article_number=article_num,
            part=self.current_part,
            part_title=self.current_part_title,
            article_title=title,
            text=text,
            full_citation=f"Article {article_num}",
            chunk_type="article",
        )

        return chunk

    def _split_into_clauses(self, text: str) -> List[str]:
        """
        Split article text into clauses

        Args:
            text: Article text

        Returns:
            List of clause texts
        """
        # Split by clause pattern (1), (2), (3), etc.
        clauses = re.split(r"\n(?=\(\d+\))", text)
        return [c.strip() for c in clauses if c.strip()]

    def export_to_json(self, output_path: str):
        """Export chunks to JSON file"""
        data = [chunk.to_dict() for chunk in self.chunks]

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported {len(data)} chunks to {output_path}")

    def export_to_jsonl(self, output_path: str):
        """Export chunks to JSONL file (one JSON object per line)"""
        with open(output_path, "w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

        logger.info(f"Exported {len(self.chunks)} chunks to {output_path}")

    def get_statistics(self) -> Dict:
        """Get parsing statistics"""
        parts = set(c.part for c in self.chunks if c.part)
        articles = set(c.article_number for c in self.chunks)

        total_chars = sum(len(c.text) for c in self.chunks)
        avg_chunk_size = total_chars / len(self.chunks) if self.chunks else 0

        return {
            "total_chunks": len(self.chunks),
            "unique_parts": len(parts),
            "unique_articles": len(articles),
            "total_characters": total_chars,
            "avg_chunk_size": int(avg_chunk_size),
            "parts": sorted(parts) if parts else [],
        }


# Example usage
if __name__ == "__main__":
    parser = FederalConstitutionParser()

    # Option 1: Parse from PDF
    # chunks = parser.parse_pdf("federal_constitution.pdf")

    # Option 2: Parse from HTML
    # chunks = parser.parse_html("federal_constitution.html")

    # For demonstration, let's create a sample chunk manually
    sample_chunk = LegalChunk(
        article_number="153",
        clause="1",
        part="XII",
        part_title="GENERAL AND MISCELLANEOUS",
        article_title="Reservation of quotas in respect of services, permits, etc.",
        text="It shall be the responsibility of the Yang di-Pertuan Agong to safeguard the special position of the Malays and natives of any of the States of Sabah and Sarawak and the legitimate interests of other communities in accordance with the provisions of this Article.",
        full_citation="Article 153(1)",
        chunk_type="article",
    )

    parser.chunks = [sample_chunk]

    # Export
    # parser.export_to_json("federal_constitution_chunks.json")
    # parser.export_to_jsonl("federal_constitution_chunks.jsonl")

    # Get statistics
    stats = parser.get_statistics()
    print(f"\nParsing Statistics:")
    print(f"Total chunks: {stats['total_chunks']}")
    print(f"Unique articles: {stats['unique_articles']}")
    print(f"Average chunk size: {stats['avg_chunk_size']} characters")
