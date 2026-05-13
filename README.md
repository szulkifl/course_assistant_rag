# Course Assistant RAG

Structural backbone for a course assistant that will use retrieval-augmented generation.

## Project Layout

```text
backend/
  app/
    main.py
    models/
    routers/
    services/
    rag_pipieline/
      loader.py
      chunker.py
      embedder.py
      vector.py
      answer.py
frontend/
  src/
```

`services/` is the business-logic layer. The `rag_pipieline/` package contains the placeholder pieces for loading, chunking, embedding, vector search, and answer generation. The directory name matches the requested structure.

## Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API runs at `http://localhost:8000`.

Useful endpoints:

- `GET /api/health`
- `POST /api/rag/ask`

## Frontend

```bash
cd frontend
npm install
npm run dev
```

The Vite dev server runs at `http://localhost:5173`.

To point the frontend at a different backend, set:

```bash
VITE_API_URL=http://localhost:8000/api
```
