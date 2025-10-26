✅ What's Built

1. Federal Constitution Parser (fc_parser)

Parses PDF/HTML versions of the Federal Constitution
Extracts Articles, Parts, Clauses hierarchically
Preserves legal structure and metadata


2. Legal Chunking Strategy (legal_chunker)

Respects legal boundaries (doesn't split mid-clause)
Configurable chunk sizes
Creates chunks with full citation metadata
Handles Articles → Clauses → Subclauses intelligently


3. Vector Store Setup (vector_store_setup)

OpenAI embeddings (text-embedding-3-small)
ChromaDB for vector storage
Hybrid search: BM25 + semantic search
Persistent storage with metadata filtering


4. Complete Pipeline (complete_pipeline)

End-to-end automation
Progress tracking and statistics
Error handling
Test retrieval included