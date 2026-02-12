import React, { useState } from "react";

export default function ExplainView({ apiUrl }) {
  const [textA, setTextA] = useState("The car engine runs on gasoline");
  const [textB, setTextB] = useState("An automobile uses a combustion motor");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const PAIR_EXAMPLES = [
    { a: "The car engine runs on gasoline", b: "An automobile uses a combustion motor", note: "Near-synonyms" },
    { a: "Python machine learning algorithms", b: "Neural network deep learning code", note: "Related concepts" },
    { a: "Running and cardiovascular fitness", b: "Quantum physics equations", note: "Different domains" },
    { a: "Electric vehicle battery technology", b: "Sustainable clean energy future", note: "Partially related" },
  ];

  const handleExplain = async () => {
    if (!textA.trim() || !textB.trim()) return;
    setLoading(true);
    setError("");
    try {
      const r = await fetch(`${apiUrl}/api/explain-similarity`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text_a: textA, text_b: textB }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Failed");
      setResult(data);
    } catch (e) {
      setError(e.message);
    }
    setLoading(false);
  };

  return (
    <div className="explain-view">
      <div className="explain-header">
        <h2 className="explain-title">Cosine Similarity Explorer</h2>
        <p className="explain-sub">
          Enter two texts to see how semantically similar they are — with the full mathematical breakdown.
        </p>
      </div>

      {/* Math Formula Card */}
      <div className="formula-card">
        <div className="formula-label">THE FORMULA</div>
        <div className="formula-display">
          <span className="formula-main">
            cos(θ) = <span className="formula-frac">
              <span className="frac-top">A · B</span>
              <span className="frac-bottom">|A| × |B|</span>
            </span>
          </span>
          <div className="formula-legend">
            <div className="legend-item"><span className="legend-sym">A, B</span>embedding vectors (1024 dims)</div>
            <div className="legend-item"><span className="legend-sym">A · B</span>dot product (sum of products)</div>
            <div className="legend-item"><span className="legend-sym">|A|</span>L2 norm (vector magnitude)</div>
            <div className="legend-item"><span className="legend-sym">θ</span>angle between vectors in space</div>
          </div>
        </div>
        <div className="similarity-scale">
          <div className="scale-bar">
            <div className="scale-fill" />
          </div>
          <div className="scale-labels">
            <span>0.0<br/><small>orthogonal<br/>unrelated</small></span>
            <span>0.5<br/><small>loosely<br/>related</small></span>
            <span>0.7<br/><small>somewhat<br/>similar</small></span>
            <span>0.85<br/><small>very<br/>similar</small></span>
            <span>1.0<br/><small>identical<br/>meaning</small></span>
          </div>
        </div>
      </div>

      {/* Example Pairs */}
      <div className="example-pairs">
        <div className="pairs-label">QUICK EXAMPLES</div>
        <div className="pairs-grid">
          {PAIR_EXAMPLES.map((p, i) => (
            <button
              key={i}
              className="pair-btn"
              onClick={() => { setTextA(p.a); setTextB(p.b); setResult(null); }}
            >
              <span className="pair-note">{p.note}</span>
              <span className="pair-a">{p.a.slice(0, 30)}...</span>
              <span className="pair-vs">vs</span>
              <span className="pair-b">{p.b.slice(0, 30)}...</span>
            </button>
          ))}
        </div>
      </div>

      {/* Input */}
      <div className="compare-inputs">
        <div className="compare-side">
          <div className="ci-label">TEXT A</div>
          <textarea
            className="ci-textarea"
            rows={3}
            value={textA}
            onChange={(e) => setTextA(e.target.value)}
            placeholder="First text..."
          />
        </div>
        <div className="compare-vs">vs</div>
        <div className="compare-side">
          <div className="ci-label">TEXT B</div>
          <textarea
            className="ci-textarea"
            rows={3}
            value={textB}
            onChange={(e) => setTextB(e.target.value)}
            placeholder="Second text..."
          />
        </div>
      </div>

      {error && <div className="error-bar">⚠ {error}</div>}

      <button
        className={`explain-btn ${loading ? "loading" : ""}`}
        onClick={handleExplain}
        disabled={loading}
      >
        {loading ? <><span className="btn-spinner-sm" /> Computing vectors...</> : "∿ Compute Similarity"}
      </button>

      {/* Result breakdown */}
      {result && <SimilarityBreakdown result={result} />}
    </div>
  );
}

function SimilarityBreakdown({ result }) {
  const pct = Math.round(result.cosine_similarity * 100);
  const color = pct > 85 ? "#10b981" : pct > 70 ? "#f59e0b" : pct > 50 ? "#3b82f6" : "#6b7280";

  // Build visual vector comparison
  const maxA = Math.max(...result.preview_a.map(Math.abs));
  const maxB = Math.max(...result.preview_b.map(Math.abs));

  return (
    <div className="similarity-result">
      {/* Big Score */}
      <div className="score-display">
        <div className="score-arc">
          <svg viewBox="0 0 120 70" className="score-svg">
            <path
              d="M 10 65 A 50 50 0 0 1 110 65"
              fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth="8" strokeLinecap="round"
            />
            <path
              d="M 10 65 A 50 50 0 0 1 110 65"
              fill="none" stroke={color} strokeWidth="8" strokeLinecap="round"
              strokeDasharray="157"
              strokeDashoffset={`${157 - (157 * result.cosine_similarity)}`}
              style={{ transition: "stroke-dashoffset 1s ease" }}
            />
            <text x="60" y="60" textAnchor="middle" fill={color} fontSize="18" fontWeight="700" fontFamily="monospace">
              {pct}%
            </text>
            <text x="60" y="72" textAnchor="middle" fill="rgba(255,255,255,0.4)" fontSize="7" fontFamily="monospace">
              {result.interpretation}
            </text>
          </svg>
        </div>
        <div className="score-meta">
          <div className="score-tag" style={{ color, borderColor: color }}>{result.interpretation}</div>
          <div className="score-formula-result">
            cos(θ) = {result.cosine_similarity.toFixed(6)}
          </div>
        </div>
      </div>

      {/* Step-by-Step Math */}
      <div className="math-steps">
        <div className="steps-label">COMPUTATION BREAKDOWN</div>
        <div className="step-cards">
          <MathStep
            num="1" label="DOT PRODUCT" formula="Σ(Aᵢ × Bᵢ)"
            value={result.dot_product.toFixed(6)}
            note={`Sum of ${result.embedding_dim} pairwise products`}
          />
          <MathStep
            num="2" label="MAGNITUDE A" formula="√(Σ Aᵢ²)"
            value={result.magnitude_a.toFixed(6)}
            note="L2 norm of vector A"
          />
          <MathStep
            num="3" label="MAGNITUDE B" formula="√(Σ Bᵢ²)"
            value={result.magnitude_b.toFixed(6)}
            note="L2 norm of vector B"
          />
          <MathStep
            num="4" label="COSINE SIMILARITY" formula="dot / (|A| × |B|)"
            value={result.cosine_similarity.toFixed(6)}
            highlight
            note={`= ${result.dot_product.toFixed(3)} / (${result.magnitude_a.toFixed(3)} × ${result.magnitude_b.toFixed(3)})`}
          />
        </div>
      </div>

      {/* Vector Comparison Visualization */}
      <div className="vector-compare">
        <div className="vc-label">VECTOR SPACE VISUALIZATION (first 12 dimensions)</div>
        <div className="vc-chart">
          <div className="vc-header">
            <span className="vc-tag a">Vector A</span>
            <span className="vc-tag b">Vector B</span>
          </div>
          <div className="vc-bars">
            {result.preview_a.map((va, i) => {
              const vb = result.preview_b[i];
              const normA = va / maxA;
              const normB = vb / maxB;
              return (
                <div key={i} className="vc-col">
                  <div className="vc-col-bars">
                    <div className="vc-bar-a-wrap">
                      <div className="vc-bar-a" style={{
                        height: `${Math.abs(normA) * 100}%`,
                        marginTop: normA < 0 ? 0 : "auto",
                        background: normA >= 0 ? "#3b82f6" : "#ef4444",
                      }} />
                    </div>
                    <div className="vc-bar-b-wrap">
                      <div className="vc-bar-b" style={{
                        height: `${Math.abs(normB) * 100}%`,
                        marginTop: normB < 0 ? 0 : "auto",
                        background: normB >= 0 ? "#f59e0b" : "#ef4444",
                      }} />
                    </div>
                  </div>
                  <div className="vc-dim-label">d{i}</div>
                </div>
              );
            })}
          </div>
        </div>
        <div className="vc-note">
          Similar-meaning texts have vectors that point in similar directions —
          high overlap across dimensions → high cosine similarity.
        </div>
      </div>
    </div>
  );
}

function MathStep({ num, label, formula, value, note, highlight }) {
  return (
    <div className={`math-step ${highlight ? "highlight" : ""}`}>
      <div className="ms-num">{num}</div>
      <div className="ms-content">
        <div className="ms-label">{label}</div>
        <div className="ms-formula">{formula}</div>
        {note && <div className="ms-note">{note}</div>}
      </div>
      <div className="ms-value">{value}</div>
    </div>
  );
}
