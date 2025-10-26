# Legal RAG HITL - Malaysian Federal Constitution

Human-in-the-Loop Framework for Enhancing Reliability of AI-Assisted Legal Analysis

## Project Structure

- `backend/` - FastAPI backend with RAG pipeline
- `frontend/` - Next.js interface for feedback collection
- `data/` - Processed legal documents and vector store
- `docs/` - Project documentation
- `scripts/` - Utility scripts

## Quick Start

### 1. Setup Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Federal Constitution

Download the Malaysian Federal Constitution PDF from https://lom.agc.gov.my/
Save to `data/raw/federal_constitution.pdf`

### 3. Run Data Pipeline
```bash
export OPENAI_API_KEY="your-key-here"
cd backend/data_pipeline
python pipeline.py --input ../../data/raw/federal_constitution.pdf --output-dir ../../data
```

### 4. Start Backend
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 5. Setup Frontend
```bash
cd frontend
npm install
npm run dev
```

## Research Questions

1. How does human feedback affect factual accuracy and citation fidelity?
2. Does feedback at retrieval vs generation stage contribute more to reliability?
3. How do experts perceive explainability before/after feedback?

## Tech Stack

- **Backend**: FastAPI, LangChain, ChromaDB, PostgreSQL
- **Frontend**: Next.js 14, TypeScript, TailwindCSS
- **LLM**: OpenAI GPT-4o-mini
- **Embeddings**: OpenAI text-embedding-3-small

## License

Academic research project - not for production use