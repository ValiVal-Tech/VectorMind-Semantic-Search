import React, { useState, useEffect } from "react";

const CATEGORY_COLORS = {
  transport: "#f59e0b",
  technology: "#3b82f6",
  health: "#10b981",
  science: "#a855f7",
  general: "#6b7280",
};

const CATEGORIES = ["general", "transport", "technology", "health", "science"];

export default function IndexView({ apiUrl, onDocAdded }) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(false);
  const [adding, setAdding] = useState(false);
  const [form, setForm] = useState({ title: "", text: "", category: "general" });
  const [formError, setFormError] = useState("");
  const [successId, setSuccessId] = useState(null);

  const fetchDocs = async () => {
    setLoading(true);
    try {
      const r = await fetch(`${apiUrl}/api/documents?limit=100`);
      if (r.ok) {
        const data = await r.json();
        setDocuments(data.documents || []);
      }
    } catch {}
    setLoading(false);
  };

  useEffect(() => { fetchDocs(); }, []);

  const handleAdd = async () => {
    if (!form.title.trim() || !form.text.trim()) {
      setFormError("Title and text are required.");
      return;
    }
    setFormError("");
    setAdding(true);
    try {
      const r = await fetch(`${apiUrl}/api/documents`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Failed to add document");
      setSuccessId(data.id);
      setForm({ title: "", text: "", category: "general" });
      await fetchDocs();
      onDocAdded?.();
      setTimeout(() => setSuccessId(null), 3000);
    } catch (e) {
      setFormError(e.message);
    }
    setAdding(false);
  };

  const handleDelete = async (id) => {
    try {
      await fetch(`${apiUrl}/api/documents/${id}`, { method: "DELETE" });
      setDocuments((prev) => prev.filter((d) => d.id !== id));
      onDocAdded?.();
    } catch {}
  };

  // Group by category
  const grouped = documents.reduce((acc, doc) => {
    const cat = doc.category || "general";
    if (!acc[cat]) acc[cat] = [];
    acc[cat].push(doc);
    return acc;
  }, {});

  return (
    <div className="index-view">
      <div className="index-layout">
        {/* Add Form */}
        <div className="add-panel">
          <div className="panel-header">
            <div className="panel-title">ADD DOCUMENT</div>
            <div className="panel-sub">Index new text into the vector store</div>
          </div>

          <div className="form-field">
            <label className="field-label">TITLE</label>
            <input
              className="field-input"
              type="text"
              placeholder="Document title..."
              value={form.title}
              onChange={(e) => setForm({ ...form, title: e.target.value })}
            />
          </div>

          <div className="form-field">
            <label className="field-label">TEXT CONTENT</label>
            <textarea
              className="field-textarea"
              placeholder="Enter text to embed and index..."
              rows={5}
              value={form.text}
              onChange={(e) => setForm({ ...form, text: e.target.value })}
            />
          </div>

          <div className="form-field">
            <label className="field-label">CATEGORY</label>
            <div className="cat-selector">
              {CATEGORIES.map((cat) => (
                <button
                  key={cat}
                  className={`cat-btn ${form.category === cat ? "active" : ""}`}
                  style={{
                    "--cat": CATEGORY_COLORS[cat],
                    borderColor: form.category === cat ? CATEGORY_COLORS[cat] : "transparent",
                    color: form.category === cat ? CATEGORY_COLORS[cat] : undefined,
                  }}
                  onClick={() => setForm({ ...form, category: cat })}
                >
                  {cat}
                </button>
              ))}
            </div>
          </div>

          {formError && <div className="form-error">⚠ {formError}</div>}
          {successId && (
            <div className="form-success">
              ✓ Document indexed — ID: <code>{successId.split("-")[0]}...</code>
            </div>
          )}

          <button
            className={`add-btn ${adding ? "loading" : ""}`}
            onClick={handleAdd}
            disabled={adding}
          >
            {adding ? (
              <><span className="btn-spinner-sm" /> Embedding...</>
            ) : (
              "⊞ Index Document"
            )}
          </button>

          {/* Pipeline visualization */}
          <div className="pipeline-viz">
            <div className="pv-label">INDEXING PIPELINE</div>
            <div className="pv-flow">
              <div className="pv-step">Text</div>
              <div className="pv-arrow">→</div>
              <div className="pv-step active">Voyage<br/>Embed</div>
              <div className="pv-arrow">→</div>
              <div className="pv-step">1024d<br/>Vector</div>
              <div className="pv-arrow">→</div>
              <div className="pv-step active">ChromaDB<br/>HNSW</div>
              <div className="pv-arrow">→</div>
              <div className="pv-step">Indexed</div>
            </div>
          </div>
        </div>

        {/* Document List */}
        <div className="docs-panel">
          <div className="panel-header">
            <div className="panel-title">
              INDEX CONTENTS
              <span className="doc-count">{documents.length} docs</span>
            </div>
            <button className="refresh-btn" onClick={fetchDocs}>↻ Refresh</button>
          </div>

          {loading ? (
            <div className="loading-state">
              <span className="loading-spinner-lg" />
            </div>
          ) : (
            <div className="category-groups">
              {Object.entries(grouped).sort().map(([cat, docs]) => (
                <div key={cat} className="cat-group">
                  <div className="cat-group-header" style={{ color: CATEGORY_COLORS[cat] }}>
                    <span className="cat-dot" style={{ background: CATEGORY_COLORS[cat] }} />
                    {cat.toUpperCase()}
                    <span className="cat-group-count">{docs.length}</span>
                  </div>
                  <div className="doc-list">
                    {docs.map((doc) => (
                      <DocRow
                        key={doc.id}
                        doc={doc}
                        catColor={CATEGORY_COLORS[cat]}
                        onDelete={() => handleDelete(doc.id)}
                      />
                    ))}
                  </div>
                </div>
              ))}
              {documents.length === 0 && (
                <div className="empty-index">No documents indexed yet.</div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function DocRow({ doc, catColor, onDelete }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="doc-row">
      <div className="dr-left" onClick={() => setExpanded(!expanded)}>
        <div className="dr-title">{doc.title}</div>
        {expanded && <div className="dr-text">{doc.text}</div>}
        {doc.embedding_preview && doc.embedding_preview.length > 0 && (
          <div className="dr-vector">
            <span className="dr-vec-label">vec[0:8]</span>
            {doc.embedding_preview.slice(0, 8).map((v, i) => (
              <span key={i} className="dr-dim" style={{ opacity: 0.5 + Math.abs(v) * 2 }}>
                {v.toFixed(2)}
              </span>
            ))}
          </div>
        )}
      </div>
      <button className="dr-delete" onClick={onDelete} title="Remove from index">
        ✕
      </button>
    </div>
  );
}
