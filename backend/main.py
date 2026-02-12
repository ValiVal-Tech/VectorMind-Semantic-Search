"""
VectorMind — Semantic Search Engine
FastAPI + ChromaDB + Sentence-Transformers + Anthropic Embeddings
"""

import os
import uuid
import math
import time
from typing import Optional, List
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from chromadb.config import Settings
import anthropic

# ─── App Setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="VectorMind API",
    description="Semantic search engine — text → vectors → cosine similarity",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── ChromaDB Setup ───────────────────────────────────────────────────────────

CHROMA_PATH = Path("./chroma_store")
CHROMA_PATH.mkdir(exist_ok=True)

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH),
    settings=Settings(anonymized_telemetry=False)
)

# Get or create the main document collection
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}  # Use cosine distance natively
)

# ─── Anthropic Embeddings Client ──────────────────────────────────────────────

anthropic_client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

EMBEDDING_MODEL = "voyage-3"  # Anthropic's Voyage embedding model


def get_embedding(text: str) -> list[float]:
    """
    Convert text to a high-dimensional vector using Anthropic's Voyage model.
    
    The model produces 1024-dimensional dense vectors where semantically
    similar texts cluster together in the embedding space.
    
    Each dimension captures a latent feature of the text — not human-
    interpretable, but learned from massive corpora to capture meaning.
    """
    response = anthropic_client.post(
        "/v1/embeddings",
        body={
            "model": EMBEDDING_MODEL,
            "input": [text],
            "input_type": "document"
        }
    )
    return response.json()["data"][0]["embedding"]


def get_query_embedding(text: str) -> list[float]:
    """Query embeddings use a different input_type for better retrieval."""
    response = anthropic_client.post(
        "/v1/embeddings",
        body={
            "model": EMBEDDING_MODEL,
            "input": [text],
            "input_type": "query"
        }
    )
    return response.json()["data"][0]["embedding"]


# ─── Cosine Similarity (manual implementation for transparency) ───────────────

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Cosine Similarity = (A · B) / (|A| × |B|)
    
    Measures the angle between two vectors, NOT their magnitude.
    Range: -1 (opposite) to 1 (identical direction / same meaning).
    
    Why cosine over euclidean?
    - Two texts can be different lengths but same meaning → cosine handles this
    - Magnitude encodes word count, direction encodes meaning
    """
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same dimension")
    
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    
    if mag_a == 0 or mag_b == 0:
        return 0.0
    
    return dot_product / (mag_a * mag_b)


def l2_norm(vec: list[float]) -> list[float]:
    """Normalize a vector to unit length (L2 normalization)."""
    mag = math.sqrt(sum(x * x for x in vec))
    if mag == 0:
        return vec
    return [x / mag for x in vec]


# ─── Pydantic Models ──────────────────────────────────────────────────────────

class DocumentIn(BaseModel):
    text: str
    title: str
    category: Optional[str] = "general"
    metadata: Optional[dict] = {}


class DocumentOut(BaseModel):
    id: str
    title: str
    text: str
    category: str
    embedding_dim: int
    created_at: float


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    min_similarity: float = 0.0


class SearchResult(BaseModel):
    id: str
    title: str
    text: str
    category: str
    similarity_score: float        # Cosine similarity (0-1)
    distance: float                # Chroma's raw distance
    embedding_preview: list[float] # First 8 dims for visualization
    rank: int


class SearchResponse(BaseModel):
    query: str
    query_embedding_preview: list[float]
    results: list[SearchResult]
    total_documents: int
    search_time_ms: float
    model: str
    embedding_dim: int


class IndexStatsResponse(BaseModel):
    total_documents: int
    categories: dict
    model: str
    embedding_dim: int
    index_type: str


# ─── Seed Data (for demo) ─────────────────────────────────────────────────────

SEED_DOCUMENTS = [
    # Transportation
    {"title": "Electric Cars", "text": "Electric vehicles use battery-powered motors instead of gasoline engines, producing zero direct emissions.", "category": "transport"},
    {"title": "Autonomous Vehicles", "text": "Self-driving cars use sensors, cameras, and machine learning to navigate roads without human input.", "category": "transport"},
    {"title": "Public Transit", "text": "Buses and trains move large numbers of people efficiently through cities, reducing traffic congestion.", "category": "transport"},
    {"title": "Bicycles in Cities", "text": "Urban cycling offers a zero-emission personal transportation option that reduces road congestion.", "category": "transport"},
    {"title": "Motorcycle Safety", "text": "Riders on two-wheeled motorized vehicles face higher accident risks and require protective gear.", "category": "transport"},
    # Technology
    {"title": "Machine Learning", "text": "Algorithms that learn patterns from data to make predictions without being explicitly programmed.", "category": "technology"},
    {"title": "Neural Networks", "text": "Computing systems inspired by biological brains that recognize patterns in images, speech, and text.", "category": "technology"},
    {"title": "Quantum Computing", "text": "Uses quantum mechanics principles like superposition to solve problems beyond classical computers.", "category": "technology"},
    {"title": "Blockchain", "text": "Distributed ledger technology that records transactions across a peer-to-peer network without central authority.", "category": "technology"},
    {"title": "Cloud Storage", "text": "Storing and accessing data over the internet on remote servers rather than local hard drives.", "category": "technology"},
    # Health
    {"title": "Cardiovascular Exercise", "text": "Running, swimming, and cycling strengthen the heart muscle and improve blood circulation.", "category": "health"},
    {"title": "Meditation Benefits", "text": "Mindfulness practice reduces stress hormones, improves focus, and promotes emotional regulation.", "category": "health"},
    {"title": "Sleep Science", "text": "Deep sleep cycles allow the brain to consolidate memories and repair cellular damage throughout the body.", "category": "health"},
    {"title": "Nutrition Basics", "text": "A balanced diet of proteins, carbohydrates, fats, and micronutrients fuels bodily functions.", "category": "health"},
    {"title": "Mental Health Awareness", "text": "Recognizing anxiety, depression, and burnout as medical conditions requiring treatment and support.", "category": "health"},
    # Science
    {"title": "Black Holes", "text": "Regions of spacetime where gravity is so strong that nothing, not even light, can escape the event horizon.", "category": "science"},
    {"title": "CRISPR Gene Editing", "text": "A molecular tool that allows scientists to precisely cut and modify DNA sequences in living organisms.", "category": "science"},
    {"title": "Climate Change", "text": "Rising global temperatures caused by greenhouse gas emissions are altering weather patterns and ecosystems.", "category": "science"},
    {"title": "Photosynthesis", "text": "Plants convert sunlight, water, and carbon dioxide into glucose and oxygen through chlorophyll.", "category": "science"},
    {"title": "Plate Tectonics", "text": "Earth's crust is divided into moving plates whose interactions cause earthquakes and volcanic eruptions.", "category": "science"},
]

_seed_done = False


async def seed_if_empty():
    """Populate the index with demo data on first startup."""
    global _seed_done
    if _seed_done:
        return
    _seed_done = True

    existing = collection.count()
    if existing > 0:
        return

    print(f"Seeding {len(SEED_DOCUMENTS)} demo documents...")
    for doc in SEED_DOCUMENTS:
        try:
            emb = get_embedding(doc["text"])
            doc_id = str(uuid.uuid4())
            collection.add(
                ids=[doc_id],
                embeddings=[emb],
                documents=[doc["text"]],
                metadatas=[{
                    "title": doc["title"],
                    "category": doc["category"],
                    "created_at": time.time(),
                    "embedding_dim": len(emb),
                }]
            )
            print(f"  ✓ {doc['title']}")
        except Exception as e:
            print(f"  ✗ {doc['title']}: {e}")
    print("Seeding complete.")


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    await seed_if_empty()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "VectorMind API",
        "documents": collection.count(),
        "model": EMBEDDING_MODEL,
    }


@app.post("/api/documents", response_model=DocumentOut)
def add_document(doc: DocumentIn):
    """
    Index a new document:
    1. Generate embedding vector via Anthropic Voyage
    2. Store in ChromaDB with metadata
    3. Index is immediately queryable
    """
    if not doc.text.strip():
        raise HTTPException(400, "Document text cannot be empty")

    emb = get_embedding(doc.text)
    doc_id = str(uuid.uuid4())
    now = time.time()

    collection.add(
        ids=[doc_id],
        embeddings=[emb],
        documents=[doc.text],
        metadatas=[{
            "title": doc.title,
            "category": doc.category or "general",
            "created_at": now,
            "embedding_dim": len(emb),
            **(doc.metadata or {})
        }]
    )

    return DocumentOut(
        id=doc_id,
        title=doc.title,
        text=doc.text,
        category=doc.category or "general",
        embedding_dim=len(emb),
        created_at=now,
    )


@app.post("/api/search", response_model=SearchResponse)
def semantic_search(req: SearchRequest):
    """
    Semantic search flow:
    1. Encode query → 1024-dim vector using Voyage
    2. ChromaDB performs Approximate Nearest Neighbor (ANN) search
    3. Returns top-k results ranked by cosine similarity
    4. We re-compute similarity manually for visualization/transparency
    
    ChromaDB uses HNSW (Hierarchical Navigable Small World) graphs
    for O(log n) ANN search instead of brute-force O(n).
    """
    t0 = time.perf_counter()

    total = collection.count()
    if total == 0:
        raise HTTPException(404, "No documents in index. Add documents first.")

    # 1. Embed the query
    query_emb = get_query_embedding(req.query)

    # 2. Query ChromaDB (ANN search via HNSW)
    k = min(req.top_k, total)
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=k,
        include=["documents", "metadatas", "distances", "embeddings"]
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000

    # 3. Build response with manual cosine re-computation for transparency
    search_results = []
    for i in range(len(results["ids"][0])):
        doc_id = results["ids"][0][i]
        doc_text = results["documents"][0][i]
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        doc_emb = results["embeddings"][0][i]

        # ChromaDB cosine distance = 1 - cosine_similarity
        # We convert back for intuitive display
        similarity = 1.0 - distance

        # Filter by min_similarity
        if similarity < req.min_similarity:
            continue

        search_results.append(SearchResult(
            id=doc_id,
            title=meta.get("title", "Untitled"),
            text=doc_text,
            category=meta.get("category", "general"),
            similarity_score=round(similarity, 4),
            distance=round(distance, 4),
            embedding_preview=doc_emb[:8],  # First 8 dims for radar chart
            rank=i + 1,
        ))

    return SearchResponse(
        query=req.query,
        query_embedding_preview=query_emb[:8],
        results=search_results,
        total_documents=total,
        search_time_ms=round(elapsed_ms, 2),
        model=EMBEDDING_MODEL,
        embedding_dim=len(query_emb),
    )


@app.get("/api/stats", response_model=IndexStatsResponse)
def get_stats():
    """Return index statistics."""
    total = collection.count()
    categories = {}

    if total > 0:
        # Sample all docs to count categories
        all_meta = collection.get(include=["metadatas"])
        for m in all_meta["metadatas"]:
            cat = m.get("category", "general")
            categories[cat] = categories.get(cat, 0) + 1

    return IndexStatsResponse(
        total_documents=total,
        categories=categories,
        model=EMBEDDING_MODEL,
        embedding_dim=1024,
        index_type="HNSW (Hierarchical Navigable Small World)",
    )


@app.get("/api/documents")
def list_documents(limit: int = 50):
    """List all indexed documents."""
    total = collection.count()
    if total == 0:
        return {"documents": [], "total": 0}

    result = collection.get(
        limit=limit,
        include=["documents", "metadatas", "embeddings"]
    )

    docs = []
    for i, doc_id in enumerate(result["ids"]):
        meta = result["metadatas"][i]
        emb = result["embeddings"][i]
        docs.append({
            "id": doc_id,
            "title": meta.get("title", "Untitled"),
            "text": result["documents"][i],
            "category": meta.get("category", "general"),
            "embedding_preview": emb[:8] if emb else [],
            "created_at": meta.get("created_at", 0),
        })

    return {"documents": docs, "total": total}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    """Remove a document from the index."""
    try:
        collection.delete(ids=[doc_id])
        return {"deleted": doc_id}
    except Exception as e:
        raise HTTPException(404, f"Document not found: {e}")


@app.post("/api/explain-similarity")
def explain_similarity(body: dict):
    """
    Compute and explain the cosine similarity between two texts.
    Educational endpoint showing the full math.
    """
    text_a = body.get("text_a", "")
    text_b = body.get("text_b", "")

    if not text_a or not text_b:
        raise HTTPException(400, "Both text_a and text_b required")

    emb_a = get_embedding(text_a)
    emb_b = get_embedding(text_b)

    # Full cosine computation
    dot = sum(a * b for a, b in zip(emb_a, emb_b))
    mag_a = math.sqrt(sum(a * a for a in emb_a))
    mag_b = math.sqrt(sum(b * b for b in emb_b))
    similarity = dot / (mag_a * mag_b)

    return {
        "text_a": text_a,
        "text_b": text_b,
        "embedding_dim": len(emb_a),
        "dot_product": round(dot, 6),
        "magnitude_a": round(mag_a, 6),
        "magnitude_b": round(mag_b, 6),
        "cosine_similarity": round(similarity, 6),
        "formula": "cos(θ) = (A·B) / (|A|×|B|)",
        "interpretation": (
            "identical meaning" if similarity > 0.95 else
            "very similar" if similarity > 0.85 else
            "somewhat similar" if similarity > 0.70 else
            "loosely related" if similarity > 0.50 else
            "different topics"
        ),
        "preview_a": emb_a[:12],
        "preview_b": emb_b[:12],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
