import { useEffect, useRef, useState } from "react";
import { api, prettyCategory } from "../api.js";
import InspectionDetail from "../components/InspectionDetail.jsx";

export default function Inspect() {
  const [models, setModels] = useState(null);
  const [category, setCategory] = useState("");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const inputRef = useRef(null);

  useEffect(() => {
    api.models()
      .then((m) => { setModels(m); if (m.length) setCategory(m[0].category); })
      .catch(() => setError("Can't reach the API. Is `inspector serve` running?"));
  }, []);

  useEffect(() => {
    if (!file) return setPreview(null);
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function choose(f) {
    if (!f) return;
    if (!f.type.startsWith("image/")) return setError("That file isn't an image.");
    setError(""); setResult(null); setFile(f);
  }

  async function run() {
    setBusy(true); setError("");
    try { setResult(await api.inspect(category, file)); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  if (models && models.length === 0) {
    return (
      <div className="empty">
        <h1>No trained models yet</h1>
        <p>Train at least one product category, then reload this page:</p>
        <pre>inspector train --data-root data/mvtec --category bottle</pre>
      </div>
    );
  }

  return (
    <>
      <div className="page-head">
        <h1>Inspect a part</h1>
        <p>Compares the photo with defect-free examples of the same product and marks anything unusual.</p>
      </div>

      <div className="inspect-bar">
        <label className="field">
          <span>Product</span>
          <select value={category} onChange={(e) => { setCategory(e.target.value); setResult(null); }}>
            {(models ?? []).map((m) => (
              <option key={m.category} value={m.category}>{prettyCategory(m.category)}</option>
            ))}
          </select>
        </label>

        <div
          className={`drop ${dragging ? "drop-active" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files[0]); }}
        >
          {preview && <img src={preview} alt="" className="drop-thumb" />}
          <span className="drop-text">
            {file ? file.name : "Drop a photo here, or"}
          </span>
          <button type="button" className="btn btn-quiet" onClick={() => inputRef.current.click()}>
            {file ? "Choose another" : "Choose a photo"}
          </button>
          <input ref={inputRef} type="file" accept="image/*" hidden
                 onChange={(e) => choose(e.target.files[0])} />
        </div>

        <button className="btn btn-primary" disabled={!file || !category || busy} onClick={run}>
          {busy ? "Inspecting…" : "Inspect"}
        </button>
      </div>

      {error && <p className="error" role="alert">{error}</p>}

      {result ? (
        <div className="result" aria-live="polite">
          <InspectionDetail record={result} onReviewed={setResult} />
        </div>
      ) : (
        <p className="hint">Results are saved to History automatically.</p>
      )}
    </>
  );
}
