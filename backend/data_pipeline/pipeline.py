"""
Complete End-to-End Data Pipeline
Federal Constitution → Parsed → Chunked → Embedded → Vector Store

Usage:
    python pipeline.py --input federal_constitution.pdf --output-dir ./data
"""

import argparse
import os
import json
from pathlib import Path
import logging
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# Import your modules (assumes they're in same directory or installed)
# from fc_parser import FederalConstitutionParser, LegalChunk
# from legal_chunker import LegalChunker, ChunkConfig
# from vector_store_setup import build_vector_store_pipeline, LegalVectorStore

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DataPipeline:
    """Complete data processing pipeline"""

    def __init__(
        self, input_path: str, output_dir: str = "./data", openai_api_key: str = None
    ):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")

        # Output paths
        self.parsed_output = self.output_dir / "parsed_articles.json"
        self.chunked_output = self.output_dir / "chunked_articles.json"
        self.vector_db_dir = self.output_dir / "vector_store"
        self.stats_output = self.output_dir / "pipeline_stats.json"

        self.stats = {
            "started_at": datetime.now().isoformat(),
            "input_file": str(self.input_path),
            "stages": {},
        }

    def run(self):
        """Execute complete pipeline"""
        logger.info("=" * 60)
        logger.info("FEDERAL CONSTITUTION DATA PIPELINE")
        logger.info("=" * 60)

        try:
            # Stage 1: Parse
            parsed_chunks = self.stage_parse()

            # Stage 2: Chunk
            chunked_data = self.stage_chunk(parsed_chunks)

            # Stage 3: Embed & Store
            if self.openai_api_key:
                vector_store = self.stage_embed_and_store(chunked_data)

                # Stage 4: Test retrieval
                self.stage_test_retrieval(vector_store)
            else:
                logger.warning("No OpenAI API key provided. Skipping embedding stage.")
                logger.info(
                    "Set OPENAI_API_KEY environment variable to enable embeddings."
                )

            # Save statistics
            self.stats["completed_at"] = datetime.now().isoformat()
            self.stats["success"] = True
            self._save_stats()

            logger.info("=" * 60)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 60)
            self._print_summary()

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            self.stats["success"] = False
            self.stats["error"] = str(e)
            self._save_stats()
            raise

    def stage_parse(self):
        """Stage 1: Parse PDF/HTML into structured articles"""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 1: PARSING")
        logger.info("=" * 60)

        # Import parser
        from fc_parser import FederalConstitutionParser

        parser = FederalConstitutionParser()

        # Determine file type and parse
        if self.input_path.suffix.lower() == ".pdf":
            logger.info(f"Parsing PDF: {self.input_path}")
            chunks = parser.parse_pdf(str(self.input_path))
        elif self.input_path.suffix.lower() in [".html", ".htm"]:
            logger.info(f"Parsing HTML: {self.input_path}")
            chunks = parser.parse_html(str(self.input_path))
        else:
            raise ValueError(f"Unsupported file type: {self.input_path.suffix}")

        # Export parsed data
        parser.export_to_json(str(self.parsed_output))

        # Get statistics
        parse_stats = parser.get_statistics()
        self.stats["stages"]["parsing"] = parse_stats

        logger.info(f"✓ Parsed {parse_stats['total_chunks']} articles")
        logger.info(f"✓ Found {parse_stats['unique_parts']} parts")
        logger.info(f"✓ Saved to: {self.parsed_output}")

        return chunks

    def stage_chunk(self, parsed_chunks):
        """Stage 2: Intelligent chunking with legal structure"""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 2: CHUNKING")
        logger.info("=" * 60)

        from legal_chunker import LegalChunker, ChunkConfig

        # Configure chunking strategy
        config = ChunkConfig(
            max_chunk_size=1000,
            min_chunk_size=200,
            overlap_size=100,
            respect_boundaries=True,
            include_context=True,
        )

        logger.info(
            f"Chunking config: max_size={config.max_chunk_size}, "
            f"min_size={config.min_chunk_size}, overlap={config.overlap_size}"
        )

        chunker = LegalChunker(config)
        chunked_data = chunker.chunk_all(parsed_chunks)

        # Save chunked data
        with open(self.chunked_output, "w", encoding="utf-8") as f:
            json.dump(chunked_data, f, indent=2, ensure_ascii=False)

        # Get statistics
        chunk_stats = chunker.get_chunk_statistics(chunked_data)
        self.stats["stages"]["chunking"] = chunk_stats

        logger.info(f"✓ Created {chunk_stats['total_chunks']} chunks")
        logger.info(f"✓ Avg chunk size: {chunk_stats['avg_size']:.0f} chars")
        logger.info(f"✓ Chunks with clauses: {chunk_stats['with_clauses']}")
        logger.info(f"✓ Saved to: {self.chunked_output}")

        return chunked_data

    def stage_embed_and_store(self, chunked_data):
        """Stage 3: Generate embeddings and create vector store"""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 3: EMBEDDING & VECTOR STORE")
        logger.info("=" * 60)

        from vector_store_setup import EmbeddingGenerator, LegalVectorStore

        # Initialize embedding generator
        logger.info("Initializing OpenAI embeddings (text-embedding-3-small)...")
        embedding_gen = EmbeddingGenerator(api_key=self.openai_api_key)

        # Initialize vector store
        logger.info(f"Creating vector store at: {self.vector_db_dir}")
        vector_store = LegalVectorStore(
            collection_name="federal_constitution",
            persist_directory=str(self.vector_db_dir),
            embedding_generator=embedding_gen,
        )

        # Add chunks (this will generate embeddings and build indices)
        logger.info("Generating embeddings and building indices...")
        logger.info("This may take a few minutes depending on document size...")
        vector_store.add_chunks(chunked_data)

        # Get statistics
        store_stats = vector_store.get_statistics()
        self.stats["stages"]["vector_store"] = store_stats

        logger.info(f"✓ Vector store created with {store_stats['total_chunks']} chunks")
        logger.info(
            f"✓ BM25 index: {'Built' if store_stats['has_bm25'] else 'Not built'}"
        )
        logger.info(f"✓ Saved to: {self.vector_db_dir}")

        return vector_store

    def stage_test_retrieval(self, vector_store):
        """Stage 4: Test retrieval with sample queries"""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 4: TESTING RETRIEVAL")
        logger.info("=" * 60)

        test_queries = [
            "Can Parliament amend Article 153?",
            "What is the special position of the Malays?",
            "How can the Constitution be amended?",
        ]

        test_results = []

        for query in test_queries:
            logger.info(f"\nQuery: '{query}'")

            # Test hybrid search
            results = vector_store.hybrid_search(query, k=3)

            logger.info(
                f"Top result: Article {results[0]['metadata']['article_number']} "
                f"(score: {results[0]['combined_score']:.3f})"
            )

            test_results.append(
                {
                    "query": query,
                    "top_article": results[0]["metadata"]["full_citation"],
                    "top_score": float(results[0]["combined_score"]),
                }
            )

        self.stats["stages"]["test_retrieval"] = {
            "queries_tested": len(test_queries),
            "results": test_results,
        }

        logger.info("\n✓ Retrieval tests completed")

    def _save_stats(self):
        """Save pipeline statistics"""
        with open(self.stats_output, "w") as f:
            json.dump(self.stats, f, indent=2)
        logger.info(f"\nStatistics saved to: {self.stats_output}")

    def _print_summary(self):
        """Print final summary"""
        print("\n" + "=" * 60)
        print("PIPELINE SUMMARY")
        print("=" * 60)

        if "parsing" in self.stats["stages"]:
            parse = self.stats["stages"]["parsing"]
            print(f"\n📄 Parsing:")
            print(f"   Articles parsed: {parse.get('total_chunks', 'N/A')}")
            print(f"   Parts found: {parse.get('unique_parts', 'N/A')}")

        if "chunking" in self.stats["stages"]:
            chunk = self.stats["stages"]["chunking"]
            print(f"\n✂️  Chunking:")
            print(f"   Total chunks: {chunk.get('total_chunks', 'N/A')}")
            print(f"   Avg size: {chunk.get('avg_size', 'N/A'):.0f} chars")

        if "vector_store" in self.stats["stages"]:
            store = self.stats["stages"]["vector_store"]
            print(f"\n🔍 Vector Store:")
            print(f"   Embedded chunks: {store.get('total_chunks', 'N/A')}")
            print(f"   BM25 index: {'✓' if store.get('has_bm25') else '✗'}")

        print(f"\n📁 Output Directory: {self.output_dir}")
        print(f"   - Parsed articles: {self.parsed_output.name}")
        print(f"   - Chunked data: {self.chunked_output.name}")
        print(f"   - Vector store: {self.vector_db_dir.name}/")
        print(f"   - Statistics: {self.stats_output.name}")

        print("\n✅ Ready for RAG system integration!")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Federal Constitution Data Processing Pipeline"
    )

    parser.add_argument(
        "--input", required=True, help="Path to Federal Constitution PDF or HTML file"
    )

    parser.add_argument(
        "--output-dir",
        default="./data",
        help="Output directory for processed data (default: ./data)",
    )

    parser.add_argument(
        "--api-key", help="OpenAI API key (or set OPENAI_API_KEY env var)"
    )

    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip embedding generation (parse and chunk only)",
    )

    args = parser.parse_args()

    # Validate input file
    if not Path(args.input).exists():
        parser.error(f"Input file not found: {args.input}")

    # Check for API key if not skipping embeddings
    if not args.skip_embeddings:
        api_key = args.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.warning("No OpenAI API key provided. Will skip embedding stage.")
            logger.info("Provide --api-key or set OPENAI_API_KEY environment variable.")
    else:
        api_key = None

    # Run pipeline
    pipeline = DataPipeline(
        input_path=args.input, output_dir=args.output_dir, openai_api_key=api_key
    )

    pipeline.run()


if __name__ == "__main__":
    # For testing without command line
    # Uncomment and modify for your use case:

    # pipeline = DataPipeline(
    #     input_path="federal_constitution.pdf",
    #     output_dir="./data",
    #     openai_api_key="your-api-key-here"
    # )
    # pipeline.run()

    main()
