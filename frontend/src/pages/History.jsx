import { useCallback, useEffect, useState } from "react";
import { api, formatTime, prettyCategory } from "../api.js";
import InspectionDetail, { SeverityTag, VERDICT_LABEL } from "../components/InspectionDetail.jsx";

const PAGE = 20;

export default function History() {
  const [filters, setFilters] = useState({ category: "", verdict: "", severity: "", needs_review: "" });
  const [page, setPage] = useState(0);
  const [data, setData] = useState(null);
  const [models, setModels] = useState([]);
  const [open, setOpen] = useState(null);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    api.list({ ...filters, limit: PAGE, offset: page * PAGE })
      .then(setData).catch((e) => setError(e.message));
  }, [filters, page]);

  useEffect(load, [load]);
  useEffect(() => { api.models().then(setModels).catch(() => {}); }, []);
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && setOpen(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const setFilter = (k) => (e) => {
    setPage(0);
    setFilters({ ...filters, [k]: e.target.type === "checkbox" ? (e.target.checked ? "true" : "") : e.target.value });
  };

  function reviewed(updated) {
    setOpen(updated);
    setData((d) => d && { ...d, items: d.items.map((r) => (r.id === updated.id ? updated : r)) });
  }

  async function remove(record) {
    if (!window.confirm(`Delete inspection #${record.id}? Its images are deleted too.`)) return;
    try { await api.remove(record.id); setOpen(null); load(); }
    catch (e) { setError(e.message); }
  }

  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE)) : 1;

  return (
    <>
      <div className="page-head">
        <h1>Inspection history</h1>
        <p>{data ? `${data.total} inspection${data.total === 1 ? "" : "s"} match these filters.` : "Loading…"}</p>
      </div>

      <div className="filters">
        <label className="field"><span>Product</span>
          <select value={filters.category} onChange={setFilter("category")}>
            <option value="">All products</option>
            {models.map((m) => <option key={m.category} value={m.category}>{prettyCategory(m.category)}</option>)}
          </select>
        </label>
        <label className="field"><span>Verdict</span>
          <select value={filters.verdict} onChange={setFilter("verdict")}>
            <option value="">Any</option><option value="DEFECT">Defect</option>
            <option value="UNSURE">Unsure (sent to review)</option><option value="OK">Pass</option>
          </select>
        </label>
        <label className="field"><span>Severity</span>
          <select value={filters.severity} onChange={setFilter("severity")}>
            <option value="">Any</option><option value="high">High</option>
            <option value="medium">Medium</option><option value="low">Low</option><option value="none">None</option>
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={filters.needs_review === "true"} onChange={setFilter("needs_review")} />
          Only parts waiting for an inspector
        </label>
      </div>

      {error && <p className="error" role="alert">{error}</p>}

      {data && data.items.length === 0 ? (
        <div className="empty">
          <p>No inspections match. Inspect a part, or clear the filters.</p>
        </div>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>#</th><th>Time</th><th>Product</th><th>File</th>
                <th>Verdict</th><th>Inspector</th><th>Severity</th><th className="num">Score</th><th className="num">Area</th>
              </tr>
            </thead>
            <tbody>
              {data?.items.map((r) => (
                <tr key={r.id} onClick={() => setOpen(r)} tabIndex={0}
                    onKeyDown={(e) => e.key === "Enter" && setOpen(r)}>
                  <td className="num muted">{r.id}</td>
                  <td>{formatTime(r.created_at)}</td>
                  <td>{prettyCategory(r.category)}</td>
                  <td className="file">{r.filename}</td>
                  <td><span className={`verdict-chip is-${r.verdict.toLowerCase()}`}>
                    {VERDICT_LABEL[r.verdict]}</span></td>
                  <td>{r.review_label
                    ? <span className={`verdict-chip is-${r.review_label.toLowerCase()}`}>{VERDICT_LABEL[r.review_label]}</span>
                    : r.verdict === "UNSURE" ? <span className="needed">Needed</span> : <span className="muted">—</span>}</td>
                  <td><SeverityTag severity={r.severity} /></td>
                  <td className="num">{r.score.toFixed(2)}</td>
                  <td className="num">{r.defect_area_pct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {pages > 1 && (
        <div className="pager">
          <button className="btn btn-quiet" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
          <span>Page {page + 1} of {pages}</span>
          <button className="btn btn-quiet" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next</button>
        </div>
      )}

      {open && (
        <div className="drawer-backdrop" onClick={() => setOpen(null)}>
          <aside className="drawer" role="dialog" aria-modal="true"
                 aria-label={`Inspection ${open.id}`} onClick={(e) => e.stopPropagation()}>
            <div className="drawer-head">
              <h2>Inspection #{open.id}</h2>
              <button className="btn btn-quiet" onClick={() => setOpen(null)} autoFocus>Close</button>
            </div>
            <InspectionDetail record={open} onDelete={remove} onReviewed={reviewed} />
          </aside>
        </div>
      )}
    </>
  );
}
