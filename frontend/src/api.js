async function request(path, options) {
  const res = await fetch(path, options);
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}

export const api = {
  models: () => request("/api/models"),
  stats: (days = 14) => request(`/api/stats?days=${days}`),
  list: (params = {}) => {
    const q = new URLSearchParams(
      Object.entries(params).filter(([, v]) => v !== "" && v != null)
    );
    return request(`/api/inspections?${q}`);
  },
  get: (id) => request(`/api/inspections/${id}`),
  remove: (id) => request(`/api/inspections/${id}`, { method: "DELETE" }),
  review: (id, label) => request(`/api/inspections/${id}/review`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label }),
  }),
  inspect: (category, file) => {
    const body = new FormData();
    body.append("category", category);
    body.append("file", file);
    return request("/api/inspections", { method: "POST", body });
  },
  imageUrl: (id) => `/api/inspections/${id}/image`,
  overlayUrl: (id) => `/api/inspections/${id}/overlay`,
  reportUrl: (id) => `/api/inspections/${id}/report`,
};

export const SEVERITY_LABEL = { none: "None", low: "Low", medium: "Medium", high: "High" };

export function formatTime(iso) {
  return new Date(iso).toLocaleString(undefined, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

export function prettyCategory(c) {
  const s = c.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export function capitalize(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}
