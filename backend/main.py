from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="Legal RAG HITL API",
    description="API for Malaysian Federal Constitution RAG with Human Feedback",
    version="0.1.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    return {"message": "Legal RAG HITL API", "status": "running", "version": "0.1.0"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


# TODO: Add routers
# from api import query, feedback, metrics
# app.include_router(query.router, prefix="/api")
# app.include_router(feedback.router, prefix="/api")
# app.include_router(metrics.router, prefix="/api")
