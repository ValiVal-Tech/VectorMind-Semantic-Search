import React, { useState, useRef, useEffect } from "react";

const CATEGORY_COLORS = {
  transport: "#f59e0b",
  technology: "#3b82f6",
  health: "#10b981",
  science: "#a855f7",
  general: "#6b7280",
};

export default function SearchView({ apiUrl, stats, onSearchComplete }) {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const inputRef = useRef();

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  const handleSearch = async (q = query) => {
    if (!q.trim()) return;
    setError("");
    setLoading(true);
    setResult(null);

    try {
      const res = await fetch(`${apiUrl}/api/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q.trim(), top_k: topK, min_similarity: 0.0 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Search failed");
      setResult(data);
      onSearchComplete?.(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const EXAMPLE_QUERIES = [
    "automobile and road travel",
    "mental health and wellness",
    "artificial intelligence",
    "environmental pollution",
    "physical fitness exercise",
  ];

  return (
    <div className="search-view">
      {/* Search Box */}
      <div className="search-panel">
        <div className="search-label">SEMANTIC QUERY</div>
        <div className={`search-box ${loading ? "loading" : ""}`}>
          <div className="search-icon">◎</div>
          <input
            ref={inputRef}
            className="search-input"
            type="text"
            placeholder="Enter a concept, phrase, or question..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleSearch()}
          />
          <div className="search-controls">
            <div className="topk-control">
              <span className="topk-label">top</span>
              <select
                className="topk-select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              >
                {[3, 5, 8, 10].map((k) => (
                  <option key={k} value={k}>{k}</option>
                ))}
              </select>
            </div>
            <button
              className={`search-btn ${loading ? "searching" : ""}`}
              onClick={() => handleSearch()}
              disabled={loading || !query.trim()}
            >
              {loading ? <span className="search-spinner" /> : "SEARCH →"}
            </button>
          </div>
        </div>

        {/* Example queries */}
        <div className="example-queries">
          <span className="example-label">Try:</span>
          {EXAMPLE_QUERIES.map((q) => (
            <button
              key={q}
              className="example-btn"
              onClick={() => {
                setQuery(q);
                handleSearch(q);
              }}
            >
              {q}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="error-bar">⚠ {error}</div>}

      {/* Results */}
      {result && (
        <div className="results-section">
          {/* Search metadata */}
          <div className="search-meta-row">
            <div className="meta-item">
              <span className="meta-label">QUERY VECTOR</span>
              <VectorPreview dims={result.query_embedding_preview} color="#f59e0b" />
            </div>
            <div className="meta-divider" />
            <div className="meta-item">
              <span className="meta-label">RESULTS</span>
              <span className="meta-value">{result.results.length} / {result.total_documents} docs</span>
            </div>
            <div className="meta-divider" />
            <div className="meta-item">
              <span className="meta-label">LATENCY</span>
              <span className="meta-value mono">{result.search_time_ms}ms</span>
            </div>
            <div className="meta-divider" />
            <div className="meta-item">
              <span className="meta-label">MODEL</span>
              <span className="meta-value mono">{result.model}</span>
            </div>
            <div className="meta-divider" />
            <div className="meta-item">
              <span className="meta-label">DIMENSIONS</span>
              <span className="meta-value mono">{result.embedding_dim}</span>
            </div>
          </div>

          {/* Result Cards */}
          <div className="result-list">
            {result.results.map((r, i) => (
              <ResultCard
                key={r.id}
                result={r}
                rank={i + 1}
                queryPreview={result.query_embedding_preview}
                delay={i * 60}
              />
            ))}
          </div>
        </div>
      )}

      {/* Empty state */}
      {!result && !loading && (
        <div className="empty-state">
          <div className="empty-diagram">
            <EmbeddingDiagram />
          </div>
          <div className="empty-text">
            <h3>How Semantic Search Works</h3>
            <p>
              Unlike keyword search, semantic search converts text into
              high-dimensional vectors — every word, phrase, and concept maps
              to a point in 1024-dimensional space.
            </p>
            <p>
              Similar meanings cluster together. Search finds the nearest
              neighbors by computing <strong>cosine similarity</strong> —
              the angle between your query vector and each document vector.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

// ─── Result Card ─────────────────────────────────────────────────────────────

function ResultCard({ result, rank, queryPreview, delay }) {
  const color = CATEGORY_COLORS[result.category] || "#6b7280";
  const pct = Math.round(result.similarity_score * 100);

  return (
    <div
      className="result-card"
      style={{ "--delay": `${delay}ms`, "--cat-color": color }}
    >
      {/* Rank + Category */}
      <div className="rc-rank">{String(rank).padStart(2, "0")}</div>

      <div className="rc-body">
        <div className="rc-header">
          <div className="rc-title-row">
            <span className="rc-title">{result.title}</span>
            <span className="rc-category" style={{ color, borderColor: color }}>
              {result.category}
            </span>
          </div>
          <p className="rc-text">{result.text}</p>
        </div>

        {/* Similarity Bar */}
        <div className="rc-similarity">
          <div className="sim-bar-wrap">
            <div
              className="sim-bar-fill"
              style={{ width: `${pct}%`, background: `linear-gradient(90deg, ${color}88, ${color})` }}
            />
            <div className="sim-bar-track" />
          </div>
          <div className="sim-metrics">
            <span className="sim-score" style={{ color }}>
              {(result.similarity_score * 100).toFixed(1)}%
            </span>
            <span className="sim-label">cosine similarity</span>
            <span className="sim-distance mono">dist: {result.distance.toFixed(4)}</span>
          </div>
        </div>

        {/* Vector Preview: shows first 8 dims as bars */}
        <div className="rc-vector-row">
          <span className="vec-label">DOC VECTOR [0:8]</span>
          <MiniVector dims={result.embedding_preview} color={color} />
          <span className="vec-label">QUERY VECTOR [0:8]</span>
          <MiniVector dims={queryPreview} color="#f59e0b" />
        </div>
      </div>
    </div>
  );
}

// ─── Mini Vector Visualization ────────────────────────────────────────────────

function MiniVector({ dims, color }) {
  if (!dims || dims.length === 0) return null;
  const max = Math.max(...dims.map(Math.abs));
  return (
    <div className="mini-vector">
      {dims.map((v, i) => (
        <div key={i} className="mv-bar-wrap" title={`dim[${i}]: ${v.toFixed(4)}`}>
          <div
            className="mv-bar"
            style={{
              height: `${(Math.abs(v) / max) * 100}%`,
              background: v >= 0 ? color : "#ef4444",
              opacity: 0.7 + (Math.abs(v) / max) * 0.3,
            }}
          />
        </div>
      ))}
    </div>
  );
}

// ─── Vector Preview (query) ───────────────────────────────────────────────────

function VectorPreview({ dims, color }) {
  if (!dims || dims.length === 0) return <span className="meta-value mono">—</span>;
  const max = Math.max(...dims.map(Math.abs));
  return (
    <div className="vector-preview">
      {dims.map((v, i) => (
        <div
          key={i}
          className="vp-bar"
          style={{
            height: `${(Math.abs(v) / max) * 100}%`,
            background: v >= 0 ? color : "#ef4444",
          }}
          title={`${v.toFixed(3)}`}
        />
      ))}
    </div>
  );
}

// ─── Embedding Diagram (empty state) ──────────────────────────────────────────

function EmbeddingDiagram() {
  const points = [
    { x: 45, y: 35, label: "car", color: "#f59e0b", size: 8 },
    { x: 55, y: 30, label: "vehicle", color: "#f59e0b", size: 6 },
    { x: 40, y: 45, label: "automobile", color: "#f59e0b", size: 7 },
    { x: 65, y: 55, label: "neuron", color: "#3b82f6", size: 7 },
    { x: 70, y: 45, label: "brain", color: "#3b82f6", size: 6 },
    { x: 75, y: 60, label: "neural", color: "#3b82f6", size: 5 },
    { x: 25, y: 70, label: "health", color: "#10b981", size: 7 },
    { x: 20, y: 60, label: "wellness", color: "#10b981", size: 6 },
    { x: 30, y: 78, label: "medicine", color: "#10b981", size: 5 },
  ];

  return (
    <svg viewBox="0 0 100 100" className="embedding-svg">
      {/* Grid lines */}
      {[20, 40, 60, 80].map((v) => (
        <g key={v}>
          <line x1={v} y1="0" x2={v} y2="100" stroke="rgba(255,255,255,0.04)" strokeWidth="0.5" />
          <line x1="0" y1={v} x2="100" y2={v} stroke="rgba(255,255,255,0.04)" strokeWidth="0.5" />
        </g>
      ))}
      {/* Cluster halos */}
      <circle cx="47" cy="38" r="12" fill="rgba(245,158,11,0.06)" stroke="rgba(245,158,11,0.15)" strokeWidth="0.5" />
      <circle cx="68" cy="53" r="10" fill="rgba(59,130,246,0.06)" stroke="rgba(59,130,246,0.15)" strokeWidth="0.5" />
      <circle cx="24" cy="68" r="10" fill="rgba(16,185,129,0.06)" stroke="rgba(16,185,129,0.15)" strokeWidth="0.5" />
      {/* Points */}
      {points.map((p, i) => (
        <g key={i}>
          <circle cx={p.x} cy={p.y} r={p.size / 4} fill={p.color} opacity="0.9" />
          <text x={p.x + 1.5} y={p.y + 1} fontSize="4" fill={p.color} opacity="0.7">{p.label}</text>
        </g>
      ))}
      {/* Axes */}
      <line x1="5" y1="95" x2="95" y2="95" stroke="rgba(255,255,255,0.15)" strokeWidth="0.5" />
      <line x1="5" y1="5" x2="5" y2="95" stroke="rgba(255,255,255,0.15)" strokeWidth="0.5" />
      <text x="50" y="99" fontSize="3.5" fill="rgba(255,255,255,0.3)" textAnchor="middle">dim 1 (of 1024)</text>
      <text x="2" y="50" fontSize="3.5" fill="rgba(255,255,255,0.3)" textAnchor="middle" transform="rotate(-90,2,50)">dim 2</text>
    </svg>
  );
}
