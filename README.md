# AI Community Issue Reporter Backend

FastAPI + Supabase backend implementing the PRD workflow:
- report ingestion
- AI vision + language issue classification
- duplicate clustering by nearby location
- priority updates by report volume
- department routing
- issue status tracking

## 1. Setup

From `backend/`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Your existing `.env` should include:
- `SUPABASE_URL`
- `SUPABASE_KEY`
- `SUPABASE_SERVICE_KEY`
- `OPENAI_API_KEY`

Optional env vars:
- `SUPABASE_BUCKET=reports`
- `APP_CORS_ORIGINS=*`
- `DUPLICATE_RADIUS_METERS=50`
- `DUPLICATE_EMBEDDING_THRESHOLD=0.86`
- `OPENAI_VISION_MODEL=gpt-4o-mini`
- `OPENAI_EMBEDDING_MODEL=text-embedding-3-large`

## 2. Create DB schema in Supabase

In Supabase SQL Editor, run:
- `backend/schema.sql`

Create a storage bucket named `reports` (public bucket for prototype simplicity).

## 3. Run API

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Docs:
- Swagger: `http://localhost:8000/docs`

## 4. Endpoints

- `POST /report`
  - multipart form:
    - `payload` (JSON string): `{ "description": "...", "location": { "latitude": 5.56, "longitude": -0.20 }, "image_url": "optional" }`
    - `image` (optional file)
- `GET /feed`
- `GET /department/{department_name}`
- `GET /issues?severity=&status=&department=&limit=`
- `GET /issue/{issue_id}`
- `PATCH /issue/{issue_id}` with `{ "status": "Open" | "In Progress" | "Resolved" }`
- `GET /stats`
- `GET /health`

## 5. Notes

- AI analysis is done with a live multimodal model (image + text) and returns:
  - issue type
  - severity
  - department
  - summary
  - visual signature
- Duplicate detection uses:
  - geospatial radius filter
  - embedding cosine similarity on AI-generated semantic representation
- The API is ready for your web/mobile integration; your current frontend code is static and can now be wired to these routes.
