import { useState } from "react";
import { api, capitalize, formatTime, prettyCategory, SEVERITY_LABEL } from "../api.js";

export function SeverityTag({ severity }) {
  return (
    <span className={`sev sev-${severity}`}>
      <span className="sev-dot" aria-hidden="true" />
      {SEVERITY_LABEL[severity]}
    </span>
  );
}

/** Original image with the heatmap revealed by a draggable divider. */
export function CompareView({ id }) {
  const [split, setSplit] = useState(50);
  return (
    <figure className="compare">
      <div className="compare-frame">
        <img src={api.imageUrl(id)} alt="Inspected part" />
        <img
          src={api.overlayUrl(id)}
          alt="Anomaly heatmap"
          className="compare-top"
          style={{ clipPath: `inset(0 0 0 ${split}%)` }}
        />
        <div className="compare-line" style={{ left: `${split}%` }} aria-hidden="true" />
        <input
          type="range" min="0" max="100" value={split}
          onChange={(e) => setSplit(Number(e.target.value))}
          aria-label="Drag to compare the photo with the heatmap"
        />
      </div>
      <figcaption>
        <span>Photo</span>
        <span>Drag to compare</span>
        <span>Heatmap</span>
      </figcaption>
    </figure>
  );
}

export const VERDICT_LABEL = { OK: "Pass", UNSURE: "Unsure", DEFECT: "Defect" };

export function Verdict({ record }) {
  const style = { OK: "stamp-ok", UNSURE: "stamp-unsure", DEFECT: "stamp-defect" }[record.verdict];
  return (
    <div className={`stamp ${style}`}>
      <div className="stamp-word">{VERDICT_LABEL[record.verdict]}</div>
      <div className="stamp-meta">
        {record.verdict === "UNSURE"
          ? <span>Too close to the threshold to decide automatically</span>
          : <SeverityTag severity={record.severity} />}
        <span>Action: <strong>{record.action}</strong></span>
      </div>
    </div>
  );
}

export function Figures({ record }) {
  const ratio = record.score / record.threshold;
  return (
    <dl className="figures">
      <div><dt>Product</dt><dd>{prettyCategory(record.category)}</dd></div>
      <div><dt>Anomaly score</dt><dd>{record.score.toFixed(2)}</dd></div>
      <div><dt>Threshold</dt><dd>{record.threshold.toFixed(2)}</dd></div>
      <div><dt>Score ÷ threshold</dt><dd>{ratio.toFixed(2)}×</dd></div>
      <div><dt>Flagged area</dt><dd>{record.defect_area_pct > 0 && record.defect_area_pct < 0.1 ? "<0.1" : record.defect_area_pct.toFixed(1)}%</dd></div>
      <div><dt>Location</dt><dd>{capitalize(record.location) ?? "—"}</dd></div>
      <div><dt>Inspected</dt><dd>{formatTime(record.created_at)}</dd></div>
      <div><dt>Inference</dt><dd>{Math.round(record.latency_ms)} ms</dd></div>
    </dl>
  );
}

export function Advice({ advice }) {
  return (
    <section className="advice">
      <h3>{advice.summary}</h3>
      <ol>
        {advice.steps.map((s) => <li key={s}>{s}</li>)}
      </ol>
    </section>
  );
}

export default function InspectionDetail({ record, onDelete }) {
  return (
    <div className="detail">
      <CompareView id={record.id} />
      <div className="detail-side">
        <Verdict record={record} />
        <Figures record={record} />
        <Advice advice={record.advice} />
        <div className="actions">
          <a className="btn" href={api.reportUrl(record.id)} download>
            Download PDF report
          </a>
          {onDelete && (
            <button className="btn btn-quiet" onClick={() => onDelete(record)}>
              Delete inspection
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
