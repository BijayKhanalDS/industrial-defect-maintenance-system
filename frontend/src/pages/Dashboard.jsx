import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, prettyCategory, SEVERITY_LABEL } from "../api.js";

/** Width of an element, kept up to date, so SVG text stays at a real 12px. */
function useWidth() {
  const ref = useRef(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setWidth(Math.round(e.contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

function niceTicks(max) {
  const step = max <= 5 ? 1 : Math.ceil(max / 4 / Math.pow(10, Math.floor(Math.log10(max / 4)))) *
    Math.pow(10, Math.floor(Math.log10(max / 4)));
  const top = Math.ceil(max / step) * step;
  return Array.from({ length: top / step + 1 }, (_, i) => i * step);
}

function DailyChart({ daily }) {
  const [hover, setHover] = useState(null);
  const [ref, width] = useWidth();
  const W = Math.max(width, 280), H = 220, padL = 32, padB = 26, padT = 10;
  const ticks = niceTicks(Math.max(1, ...daily.map((d) => d.total)));
  const max = ticks[ticks.length - 1];
  const step = (W - padL) / daily.length;
  const bw = Math.max(4, Math.min(28, step - 8));
  const y = (v) => padT + (H - padT - padB) * (1 - v / max);
  const day = (iso) => new Date(iso + "T00:00").toLocaleDateString(undefined, { month: "short", day: "numeric" });
  const labelEvery = Math.ceil(daily.length / Math.max(2, Math.floor(W / 90)));

  return (
    <div className="chart" ref={ref}>
      <div className="legend">
        <span><i className="key key-ok" />Passed</span>
        <span><i className="key key-unsure" />Sent to review</span>
        <span><i className="key key-defect" />Defective</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img"
           aria-label="Inspections per day, split into passed, sent to review and defective">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={padL} x2={W} y1={y(t)} y2={y(t)} className="grid" />
            <text x={padL - 8} y={y(t) + 4} className="axis" textAnchor="end">{t}</text>
          </g>
        ))}
        {daily.map((d, i) => {
          const x = padL + i * step + (step - bw) / 2;
          // Stack bottom-up: passed, sent to review, defective (2px gap between segments).
          const parts = [["ok", d.total - d.defects - d.unsure], ["unsure", d.unsure], ["defect", d.defects]];
          let base = 0;
          const segs = parts.filter(([, v]) => v > 0).map(([k, v], j) => {
            const top = y(base + v), bottom = y(base) - (j > 0 ? 2 : 0);
            base += v;
            return <rect key={k} x={x} y={top} width={bw} height={Math.max(0, bottom - top)} rx="3" className={`bar-${k}`} />;
          });
          return (
            <g key={d.date} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
              <rect x={padL + i * step} y={padT} width={step} height={H - padT - padB} fill="transparent" />
              {segs}
              {i % labelEvery === 0 && (
                <text x={x + bw / 2} y={H - 8} className="axis" textAnchor="middle">{day(d.date)}</text>
              )}
            </g>
          );
        })}
      </svg>
      {hover !== null && (
        <div className="tooltip" style={{ left: `${((padL + (hover + 0.5) * step) / W) * 100}%` }}>
          <strong>{day(daily[hover].date)}</strong>
          <span>{daily[hover].total} inspected</span>
          <span>{daily[hover].unsure} sent to review</span>
          <span>{daily[hover].defects} defective</span>
        </div>
      )}
    </div>
  );
}

function SeverityBreakdown({ bySeverity }) {
  const order = ["high", "medium", "low"];
  const total = order.reduce((s, k) => s + bySeverity[k], 0);
  if (!total) return <p className="muted">No defects recorded in this period.</p>;
  return (
    <>
      <div className="segbar" role="img"
           aria-label={order.map((k) => `${SEVERITY_LABEL[k]} ${bySeverity[k]}`).join(", ")}>
        {order.filter((k) => bySeverity[k]).map((k) => (
          <div key={k} className={`seg seg-${k}`} style={{ flexGrow: bySeverity[k] }}
               title={`${SEVERITY_LABEL[k]}: ${bySeverity[k]}`} />
        ))}
      </div>
      <ul className="seg-legend">
        {order.map((k) => (
          <li key={k}><span className={`sev sev-${k}`}><span className="sev-dot" />{SEVERITY_LABEL[k]}</span>
            <strong>{bySeverity[k]}</strong></li>
        ))}
      </ul>
    </>
  );
}

export default function Dashboard() {
  const [days, setDays] = useState(14);
  const [stats, setStats] = useState(null);
  const [models, setModels] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => { api.stats(days).then(setStats).catch((e) => setError(e.message)); }, [days]);
  useEffect(() => { api.models().then(setModels).catch(() => {}); }, []);

  if (error) return <p className="error" role="alert">{error}</p>;
  if (!stats) return <p className="muted">Loading…</p>;
  if (stats.total === 0) {
    return (
      <div className="empty">
        <h1>Nothing to show yet</h1>
        <p>Statistics appear after the first inspection. <Link to="/">Inspect a part</Link>.</p>
      </div>
    );
  }

  return (
    <>
      <div className="page-head page-head-row">
        <div>
          <h1>Dashboard</h1>
          <p>All-time totals, with the daily chart covering the selected period.</p>
        </div>
        <div className="seg-toggle" role="group" aria-label="Period">
          {[7, 14, 30].map((d) => (
            <button key={d} aria-pressed={days === d} onClick={() => setDays(d)}>{d} days</button>
          ))}
        </div>
      </div>

      <div className="tiles">
        <div className="tile"><span>Parts inspected</span><strong>{stats.total}</strong></div>
        <div className="tile"><span>Defective</span><strong>{stats.defects}</strong>
          <small className="tile-note">{(stats.defect_rate * 100).toFixed(1)}% of parts</small></div>
        <div className="tile"><span>Sent to review</span><strong>{stats.unsure}</strong>
          <small className="tile-note">
            {stats.awaiting_review ? <Link to="/history">{stats.awaiting_review} waiting for an inspector</Link>
              : `${(stats.review_rate * 100).toFixed(1)}% too close to call`}</small></div>
        <div className="tile"><span>Average inference</span>
          <strong>{stats.avg_latency_ms ? Math.round(stats.avg_latency_ms) : "—"}<small> ms</small></strong></div>
      </div>

      <section className="panel">
        <h2>Inspections per day</h2>
        <DailyChart daily={stats.daily} />
      </section>

      <div className="panel-row">
        <section className="panel">
          <h2>Defects by severity</h2>
          <SeverityBreakdown bySeverity={stats.by_severity} />
        </section>
        <section className="panel">
          <h2>By product</h2>
          <div className="scroll-x"><table className="table table-compact">
            <thead><tr><th>Product</th><th className="num">Inspected</th><th className="num">Defective</th><th>Defect rate</th></tr></thead>
            <tbody>
              {stats.by_category.map((c) => {
                const rate = c.total ? c.defects / c.total : 0;
                return (
                  <tr key={c.category}>
                    <td>{prettyCategory(c.category)}</td>
                    <td className="num">{c.total}</td>
                    <td className="num">{c.defects}</td>
                    <td><span className="ratebar"><span style={{ width: `${rate * 100}%` }} /></span>
                      <span className="num">{(rate * 100).toFixed(0)}%</span></td>
                  </tr>
                );
              })}
            </tbody>
          </table></div>
        </section>
      </div>

      <section className="panel panel-learning">
        <h2>Learning from inspector reviews</h2>
        <p className="muted">
          Every {models[0]?.update_every ?? 10} reviews, each product's model retunes its
          threshold to match inspectors, and narrows its review band when they agree with it or widens it when they don't.
        </p>
        <div className="scroll-x"><table className="table table-compact">
          <thead><tr>
            <th>Product</th><th className="num">Reviews</th><th className="num">Updates</th>
            <th className="num">Threshold</th><th className="num">Review band (±)</th><th>Next update</th>
          </tr></thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.category}>
                <td>{prettyCategory(m.category)}</td>
                <td className="num">{m.reviews_total}</td>
                <td className="num">{m.version}</td>
                <td className="num">{m.threshold.toFixed(3)}</td>
                <td className="num">{((m.review_band[1] - m.review_band[0]) / 2).toFixed(3)}</td>
                <td className="muted">{m.next_update_in === 0 ? "on the next review"
                  : `after ${m.next_update_in} more review${m.next_update_in === 1 ? "" : "s"}`}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
      </section>
    </>
  );
}
