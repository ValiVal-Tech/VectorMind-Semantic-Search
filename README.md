# VectorMind — Semantic Search Engine

> Algorithmic search beyond CRUD — text-to-vector embeddings, ChromaDB HNSW index, and cosine similarity with full mathematical transparency.

---

## The Core Problem

Traditional SQL keyword search:
```sql
SELECT * FROM docs WHERE text LIKE '%car%'
```
**Misses**: "automobile", "vehicle", "EV" — same meaning, different words.

Semantic search:
```
query "car" → vector [0.21, -0.83, 0.45, ...] (1024 dims)
doc  "automobile" → vector [0.22, -0.81, 0.47, ...]
cosine_similarity = 0.97 → MATCH ✓
```

---

## Algorithm Deep Dive

### Step 1: Text → Vector (Embedding)

Every piece of text is converted to a dense 1024-dimensional vector by Anthropic's Voyage model. This is learned from massive training data — the model maps semantically similar concepts to nearby points in the embedding space.

```python
def get_embedding(text: str) -> list[float]:
    response = anthropic_client.post(
        "/v1/embeddings",
        body={"model": "voyage-3", "input": [text], "input_type": "document"}
    )
    return response.json()["data"][0]["embedding"]  # 1024 floats
```

### Step 2: Cosine Similarity

Measures the **angle** between two vectors, not their distance. This makes it length-invariant — a short text and a long text about the same topic still match.

```
cos(θ) = (A · B) / (|A| × |B|)

Where:
  A · B  = dot product = Σ(Aᵢ × Bᵢ)    (how much they "agree" on each dimension)
  |A|    = √(Σ Aᵢ²)                      (L2 norm / magnitude)
  θ      = angle between vectors in 1024-dimensional space

Range: 0.0 (orthogonal / unrelated) → 1.0 (identical direction / same meaning)
```

Manual implementation in Python (for interview transparency):
```python
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    return dot_product / (mag_a * mag_b)
```

### Step 3: HNSW Index (ChromaDB)

Brute-force nearest neighbor search is O(n × d) — too slow for large corpora.

ChromaDB uses **HNSW (Hierarchical Navigable Small World)** graphs:
- O(log n) search complexity vs O(n) brute force
- Inspired by the "small world" network phenomenon
- Trades a small accuracy loss for massive speed gain
- Used by Spotify, Google, and most production vector DBs

```python
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}  # Use cosine distance natively
)
```

### Step 4: Query vs Document Embeddings

The Voyage model uses **asymmetric embeddings** — different input_types for queries vs documents optimizes retrieval:

```python
def get_query_embedding(text: str):    # Query mode
    return embed(text, input_type="query")

def get_embedding(text: str):          # Document mode  
    return embed(text, input_type="document")
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         React Frontend                           │
│                                                                  │
│  SearchView          IndexView            ExplainView            │
│  ─ Query input       ─ Add documents      ─ Compare two texts    │
│  ─ Results + bars    ─ See vector dims    ─ Full math breakdown  │
│  ─ Vector previews   ─ Delete from index  ─ Vector visualization │
└────────────────────────┬────────────────────────────────────────┘
                         │ REST API
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                     FastAPI Backend                              │
│                                                                  │
│  POST /api/search          POST /api/documents                  │
│    1. Embed query            1. Embed document text             │
│    2. HNSW ANN search        2. Store in ChromaDB               │
│    3. Re-rank by cosine      3. Immediately searchable          │
│    4. Return results                                             │
│                                                                  │
│  POST /api/explain-similarity  GET /api/stats                   │
│    Full cosine breakdown        Index stats                      │
└────────────────────────┬────────────────────────────────────────┘
                         │ Python SDK
                ┌────────┴────────┐
                │                 │
                ▼                 ▼
    ┌──────────────────┐  ┌────────────────────┐
    │  Anthropic API   │  │    ChromaDB         │
    │  Voyage-3 embed  │  │  HNSW vector index  │
    │  1024-dim output │  │  Persistent storage │
    └──────────────────┘  └────────────────────┘
```

---

## Project Structure

```
semantic-search/
├── backend/
│   ├── main.py              # FastAPI: search, index, explain endpoints
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.js           # Root + header + navigation
│   │   ├── App.css          # Scientific/lab-instrument aesthetic
│   │   └── components/
│   │       ├── SearchView.js    # Query UI + result cards + vector viz
│   │       ├── IndexView.js     # Document management + indexing pipeline
│   │       └── ExplainView.js   # Cosine similarity math explorer
│   ├── public/index.html
│   └── package.json
├── docker-compose.yml
├── demo.html                # Standalone demo, no backend needed
└── README.md
```

---

## Quick Start

### Docker Compose
```bash
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
docker compose up --build

# Frontend: http://localhost:3001
# API:      http://localhost:8001
# Docs:     http://localhost:8001/docs
```

### Local Dev
```bash
# Backend
cd backend && pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn main:app --port 8001 --reload

# Frontend
cd frontend && npm install && npm start
```

---

## API Reference

### Search
```http
POST /api/search
{
  "query": "electric automobile",
  "top_k": 5,
  "min_similarity": 0.0
}

Response:
{
  "query": "electric automobile",
  "query_embedding_preview": [0.21, -0.83, ...],   // First 8 dims
  "results": [
    {
      "title": "Electric Cars",
      "similarity_score": 0.9241,                  // Cosine similarity
      "distance": 0.0759,                          // 1 - similarity
      "embedding_preview": [0.22, -0.81, ...],     // Doc's first 8 dims
      "category": "transport",
      "rank": 1
    }
  ],
  "total_documents": 20,
  "search_time_ms": 12.3,
  "model": "voyage-3",
  "embedding_dim": 1024
}
```

### Explain Similarity
```http
POST /api/explain-similarity
{ "text_a": "car", "text_b": "automobile" }

Response:
{
  "dot_product": 847.23,
  "magnitude_a": 32.1,
  "magnitude_b": 33.4,
  "cosine_similarity": 0.9412,
  "formula": "cos(θ) = (A·B) / (|A|×|B|)",
  "interpretation": "very similar",
  "preview_a": [...],  // First 12 dims for visualization
  "preview_b": [...]
}
```

---

## Complexity Analysis

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Embedding | O(T) | T = token count, bounded |
| Brute force search | O(n × d) | n=docs, d=1024 dims — impractical at scale |
| HNSW search | O(log n) | Approximate, ~1% accuracy tradeoff |
| Index insert | O(log n) | HNSW graph update |
| Cosine similarity | O(d) | Single pair comparison |

---

## Why Cosine, Not Euclidean?

```
Text A (short):  "car" → vector magnitude ≈ 3
Text B (long):   "The automobile, a car and a vehicle..." → magnitude ≈ 15
Same meaning, very different magnitudes.

Euclidean distance: √Σ(Aᵢ-Bᵢ)² — penalizes the longer text unfairly
Cosine similarity: measures the ANGLE — magnitude-invariant

Both vectors can point in the same direction (= same meaning)
regardless of how "long" (high magnitude) they are.
```

---

## Interview Talking Points

1. **Embedding space**: A dense vector represents not just words but semantic relationships — "Paris is to France as Berlin is to Germany" is geometrically true in the space
2. **Why 1024 dims**: Balance between expressiveness and compute — GPT embeddings are 1536, simpler models use 384
3. **HNSW vs exact search**: At 1M docs, brute force takes ~400ms; HNSW takes ~5ms. Worth the 1-2% accuracy loss
4. **Query vs document asymmetry**: Same model, different task heads — queries are short and intent-driven; documents are longer and content-rich
5. **Retrieval-Augmented Generation (RAG)**: This semantic search is the "retrieval" step in RAG — you'd pipe the top-k results to an LLM as context
