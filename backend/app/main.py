from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import health, rag


app = FastAPI(
    title="Course Assistant RAG API",
    description="Backend API for course assistant RAG workflows.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api")
app.include_router(rag.router, prefix="/api/rag")


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Course Assistant RAG API"}
