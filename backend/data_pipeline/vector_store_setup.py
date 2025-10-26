"""
Vector Store Setup for Legal RAG System
Handles embeddings creation and vector database operations
"""

import os
from typing import List, Dict, Optional, Tuple
import json
from pathlib import Path
import logging
from dotenv import load_dotenv

load_dotenv()

# OpenAI for embeddings
from openai import OpenAI

# Vector stores
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

# For hybrid search (BM25)
from rank_bm25 import BM25Okapi
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generate embeddings using OpenAI
    """

    def __init__(self, api_key: str = None, model: str = "text-embedding-3-small"):
        """
        Initialize embedding generator

        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: Embedding model to use
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY env var or pass api_key"
            )

        self.client = OpenAI(api_key=self.api_key)
        self.model = model

        logger.info(f"Initialized EmbeddingGenerator with model: {model}")

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding
        """
        try:
            response = self.client.embeddings.create(input=text, model=self.model)
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise

    def generate_batch_embeddings(
        self, texts: List[str], batch_size: int = 50
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches

        Args:
            texts: List of texts to embed
            batch_size: Number of texts per batch

        Returns:
            List of embeddings
        """
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            # Truncate texts that are too long (roughly 8000 characters = ~2000 tokens)
            truncated_batch = []
            for text in batch:
                if len(text) > 8000:
                    truncated_text = text[:8000] + "..."
                    logger.warning(
                        f"Truncated text from {len(text)} to {len(truncated_text)} characters"
                    )
                    truncated_batch.append(truncated_text)
                else:
                    truncated_batch.append(text)

            try:
                response = self.client.embeddings.create(
                    input=truncated_batch, model=self.model
                )
                batch_embeddings = [data.embedding for data in response.data]
                embeddings.extend(batch_embeddings)

                logger.info(
                    f"Generated embeddings for batch {i//batch_size + 1} ({len(batch)} texts)"
                )

            except Exception as e:
                logger.error(f"Error in batch {i//batch_size + 1}: {e}")
                raise

        return embeddings


class LegalVectorStore:
    """
    Vector store for legal documents with hybrid search (BM25 + Semantic)
    """

    def __init__(
        self,
        collection_name: str = "federal_constitution",
        persist_directory: str = "./chroma_db",
        embedding_generator: EmbeddingGenerator = None,
    ):
        """
        Initialize vector store

        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist ChromaDB
            embedding_generator: EmbeddingGenerator instance
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_generator = embedding_generator

        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )

        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            logger.info(f"Loaded existing collection: {collection_name}")
        except:
            # Create new collection
            if embedding_generator:
                # Use custom embeddings
                self.collection = self.client.create_collection(
                    name=collection_name, metadata={"hnsw:space": "cosine"}
                )
            else:
                # Use default embeddings
                self.collection = self.client.create_collection(
                    name=collection_name,
                    embedding_function=embedding_functions.DefaultEmbeddingFunction(),
                )
            logger.info(f"Created new collection: {collection_name}")

        # BM25 index (for hybrid search)
        self.bm25 = None
        self.bm25_corpus = []
        self.bm25_ids = []

    def add_chunks(
        self, chunks: List[Dict], batch_size: int = 50, clear_existing: bool = True
    ):
        """
        Add chunks to vector store

        Args:
            chunks: List of chunk dictionaries from LegalChunker
            batch_size: Number of chunks to process at once
            clear_existing: Whether to clear existing data before adding new chunks
        """
        logger.info(f"Adding {len(chunks)} chunks to vector store...")

        # Clear existing data if requested
        if clear_existing:
            logger.info("Clearing existing collection data...")
            try:
                # Delete the collection and recreate it
                self.client.delete_collection(name=self.collection_name)
                logger.info(f"Deleted existing collection: {self.collection_name}")

                # Recreate the collection
                if self.embedding_generator:
                    self.collection = self.client.create_collection(
                        name=self.collection_name, metadata={"hnsw:space": "cosine"}
                    )
                else:
                    self.collection = self.client.create_collection(
                        name=self.collection_name,
                        embedding_function=embedding_functions.DefaultEmbeddingFunction(),
                    )
                logger.info(f"Created new collection: {self.collection_name}")
            except Exception as e:
                logger.warning(f"Could not clear existing collection: {e}")

        # Prepare data
        ids = [chunk["id"] for chunk in chunks]
        texts = [chunk["text"] for chunk in chunks]

        # Clean metadata - remove None values as ChromaDB doesn't accept them
        metadatas = []
        for chunk in chunks:
            metadata = chunk["metadata"].copy()
            # Remove None values
            metadata = {k: v for k, v in metadata.items() if v is not None}
            metadatas.append(metadata)

        # Generate embeddings if custom generator provided
        if self.embedding_generator:
            logger.info("Generating embeddings...")
            embeddings = self.embedding_generator.generate_batch_embeddings(
                texts, batch_size
            )
        else:
            embeddings = None

        # Add to Chroma in batches
        for i in range(0, len(chunks), batch_size):
            batch_ids = ids[i : i + batch_size]
            batch_texts = texts[i : i + batch_size]
            batch_metadatas = metadatas[i : i + batch_size]

            if embeddings:
                batch_embeddings = embeddings[i : i + batch_size]
                self.collection.add(
                    ids=batch_ids,
                    documents=batch_texts,
                    metadatas=batch_metadatas,
                    embeddings=batch_embeddings,
                )
            else:
                self.collection.add(
                    ids=batch_ids, documents=batch_texts, metadatas=batch_metadatas
                )

            logger.info(
                f"Added batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}"
            )

        # Build BM25 index for hybrid search
        logger.info("Building BM25 index...")
        self._build_bm25_index(chunks)

        logger.info(f"Successfully added all chunks to vector store")

    def _build_bm25_index(self, chunks: List[Dict]):
        """Build BM25 index for keyword-based retrieval"""
        self.bm25_ids = [chunk["id"] for chunk in chunks]
        self.bm25_corpus = [chunk["text"].lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(self.bm25_corpus)

        # Save BM25 index
        bm25_path = Path(self.persist_directory) / f"{self.collection_name}_bm25.pkl"
        with open(bm25_path, "wb") as f:
            pickle.dump(
                {"bm25": self.bm25, "ids": self.bm25_ids, "corpus": self.bm25_corpus}, f
            )

        logger.info(f"BM25 index saved to {bm25_path}")

    def _load_bm25_index(self):
        """Load BM25 index from disk"""
        bm25_path = Path(self.persist_directory) / f"{self.collection_name}_bm25.pkl"

        if bm25_path.exists():
            with open(bm25_path, "rb") as f:
                data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.bm25_ids = data["ids"]
                self.bm25_corpus = data["corpus"]
            logger.info("BM25 index loaded")
            return True
        return False

    def semantic_search(self, query: str, k: int = 5, where: Dict = None) -> List[Dict]:
        """
        Semantic search using vector embeddings

        Args:
            query: Search query
            k: Number of results to return
            where: Metadata filters (e.g., {"article_number": "153"})

        Returns:
            List of result dictionaries
        """
        # Generate query embedding if using custom generator
        if self.embedding_generator:
            query_embedding = self.embedding_generator.generate_embedding(query)
            results = self.collection.query(
                query_embeddings=[query_embedding], n_results=k, where=where
            )
        else:
            results = self.collection.query(
                query_texts=[query], n_results=k, where=where
            )

        # Format results
        formatted_results = []
        for i in range(len(results["ids"][0])):
            formatted_results.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                    "score": 1
                    - results["distances"][0][i],  # Convert distance to similarity
                    "method": "semantic",
                }
            )

        return formatted_results

    def bm25_search(self, query: str, k: int = 5) -> List[Dict]:
        """
        BM25 keyword-based search

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of result dictionaries
        """
        if not self.bm25:
            if not self._load_bm25_index():
                logger.warning("BM25 index not available")
                return []

        # Tokenize query
        query_tokens = query.lower().split()

        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)

        # Get top k
        top_k_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]

        # Fetch full documents from Chroma
        top_k_ids = [self.bm25_ids[i] for i in top_k_indices]
        results = self.collection.get(ids=top_k_ids, include=["documents", "metadatas"])

        # Format results
        formatted_results = []
        for i, idx in enumerate(top_k_indices):
            formatted_results.append(
                {
                    "id": self.bm25_ids[idx],
                    "text": results["documents"][i],
                    "metadata": results["metadatas"][i],
                    "score": float(scores[idx]),
                    "method": "bm25",
                }
            )

        return formatted_results

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        semantic_weight: float = 0.7,
        bm25_weight: float = 0.3,
        where: Dict = None,
    ) -> List[Dict]:
        """
        Hybrid search combining semantic and BM25

        Args:
            query: Search query
            k: Number of results to return
            semantic_weight: Weight for semantic search (0-1)
            bm25_weight: Weight for BM25 search (0-1)
            where: Metadata filters for semantic search

        Returns:
            List of result dictionaries with combined scores
        """
        # Get results from both methods (retrieve more to merge)
        retrieve_k = k * 3

        semantic_results = self.semantic_search(query, k=retrieve_k, where=where)
        bm25_results = self.bm25_search(query, k=retrieve_k)

        # Normalize scores to 0-1 range
        if semantic_results:
            max_sem_score = max(r["score"] for r in semantic_results)
            min_sem_score = min(r["score"] for r in semantic_results)
            sem_range = max_sem_score - min_sem_score or 1

            for r in semantic_results:
                r["normalized_score"] = (r["score"] - min_sem_score) / sem_range

        if bm25_results:
            max_bm25_score = max(r["score"] for r in bm25_results)
            min_bm25_score = min(r["score"] for r in bm25_results)
            bm25_range = max_bm25_score - min_bm25_score or 1

            for r in bm25_results:
                r["normalized_score"] = (r["score"] - min_bm25_score) / bm25_range

        # Merge results
        merged_scores = {}

        for result in semantic_results:
            doc_id = result["id"]
            merged_scores[doc_id] = {
                "data": result,
                "semantic_score": result["normalized_score"],
                "bm25_score": 0.0,
            }

        for result in bm25_results:
            doc_id = result["id"]
            if doc_id in merged_scores:
                merged_scores[doc_id]["bm25_score"] = result["normalized_score"]
            else:
                merged_scores[doc_id] = {
                    "data": result,
                    "semantic_score": 0.0,
                    "bm25_score": result["normalized_score"],
                }

        # Calculate final scores
        final_results = []
        for doc_id, scores in merged_scores.items():
            combined_score = (
                semantic_weight * scores["semantic_score"]
                + bm25_weight * scores["bm25_score"]
            )

            result = scores["data"].copy()
            result["combined_score"] = combined_score
            result["semantic_score"] = scores["semantic_score"]
            result["bm25_score"] = scores["bm25_score"]
            result["method"] = "hybrid"

            final_results.append(result)

        # Sort by combined score and return top k
        final_results.sort(key=lambda x: x["combined_score"], reverse=True)
        return final_results[:k]

    def get_by_article(self, article_number: str) -> List[Dict]:
        """
        Retrieve all chunks for a specific article

        Args:
            article_number: Article number (e.g., "153")

        Returns:
            List of chunks for that article
        """
        results = self.collection.get(
            where={"article_number": article_number}, include=["documents", "metadatas"]
        )

        formatted_results = []
        for i in range(len(results["ids"])):
            formatted_results.append(
                {
                    "id": results["ids"][i],
                    "text": results["documents"][i],
                    "metadata": results["metadatas"][i],
                }
            )

        return formatted_results

    def get_statistics(self) -> Dict:
        """Get vector store statistics"""
        count = self.collection.count()

        return {
            "total_chunks": count,
            "collection_name": self.collection_name,
            "persist_directory": self.persist_directory,
            "has_bm25": self.bm25 is not None,
        }

    def reset(self):
        """Delete collection and start fresh"""
        self.client.delete_collection(name=self.collection_name)
        logger.warning(f"Collection '{self.collection_name}' deleted")


# Complete pipeline function
def build_vector_store_pipeline(
    chunks_json_path: str,
    openai_api_key: str,
    collection_name: str = "federal_constitution",
    persist_directory: str = "./chroma_db",
) -> LegalVectorStore:
    """
    Complete pipeline: Load chunks → Generate embeddings → Create vector store

    Args:
        chunks_json_path: Path to chunks JSON from LegalChunker
        openai_api_key: OpenAI API key
        collection_name: Name for the collection
        persist_directory: Where to save ChromaDB

    Returns:
        LegalVectorStore instance
    """
    logger.info("Starting vector store build pipeline...")

    # Load chunks
    logger.info(f"Loading chunks from {chunks_json_path}")
    with open(chunks_json_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    logger.info(f"Loaded {len(chunks)} chunks")

    # Initialize embedding generator
    embedding_gen = EmbeddingGenerator(api_key=openai_api_key)

    # Initialize vector store
    vector_store = LegalVectorStore(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_generator=embedding_gen,
    )

    # Add chunks
    vector_store.add_chunks(chunks)

    # Get statistics
    stats = vector_store.get_statistics()
    logger.info(f"Vector store built successfully: {stats}")

    return vector_store


# Example usage and testing
if __name__ == "__main__":
    # Sample chunks for testing
    sample_chunks = [
        {
            "id": "art153_1",
            "text": "Part XII: GENERAL AND MISCELLANEOUS\nArticle 153: Reservation of quotas\n\n(1) It shall be the responsibility of the Yang di-Pertuan Agong to safeguard the special position of the Malays and natives of Sabah and Sarawak.",
            "text_only": "(1) It shall be the responsibility of the Yang di-Pertuan Agong to safeguard the special position of the Malays and natives of Sabah and Sarawak.",
            "metadata": {
                "article_number": "153",
                "article_title": "Reservation of quotas",
                "clause": "1",
                "part": "XII",
                "part_title": "GENERAL AND MISCELLANEOUS",
                "full_citation": "Article 153(1)",
                "chunk_type": "article",
                "char_count": 120,
            },
        },
        {
            "id": "art159_1",
            "text": "Part XIII: AMENDMENT OF CONSTITUTION\nArticle 159: Amendment of Constitution\n\n(1) Subject to the following provisions, this Constitution may be amended by federal law.",
            "text_only": "(1) Subject to the following provisions, this Constitution may be amended by federal law.",
            "metadata": {
                "article_number": "159",
                "article_title": "Amendment of Constitution",
                "clause": "1",
                "part": "XIII",
                "part_title": "AMENDMENT OF CONSTITUTION",
                "full_citation": "Article 159(1)",
                "chunk_type": "article",
                "char_count": 85,
            },
        },
    ]

    # Save sample chunks
    # with open('sample_chunks.json', 'w') as f:
    #     json.dump(sample_chunks, f, indent=2)

    # Test without actual API calls (for demonstration)
    print("Vector Store Setup Example")
    print("=" * 50)
    print("\nTo use:")
    print("1. Set OPENAI_API_KEY environment variable")
    print("2. Prepare chunks using LegalChunker")
    print("3. Run: vector_store = build_vector_store_pipeline('chunks.json', api_key)")
    print(
        "4. Search: results = vector_store.hybrid_search('Can Parliament amend Article 153?')"
    )
    print("\nSearch methods available:")
    print("- semantic_search(): Vector similarity search")
    print("- bm25_search(): Keyword-based search")
    print("- hybrid_search(): Combined approach (RECOMMENDED)")
    print("- get_by_article(): Retrieve all chunks for specific article")
