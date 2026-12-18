/* ShipSafe API client.
   The base URL is the origin the page is served from (FastAPI mounts the frontend at /app).
   Override with ?api=http://host:port or localStorage.shipsafe_api when opening the file directly. */

const API = (() => {
  const params = new URLSearchParams(location.search);
  let base = params.get("api");
  try {
    if (base) localStorage.setItem("shipsafe_api", base);
    base = base || localStorage.getItem("shipsafe_api");
  } catch (_) { /* storage blocked */ }
  if (!base) base = location.protocol.startsWith("http") ? location.origin : "http://localhost:8000";
  base = base.replace(/\/$/, "");

  let apiKey = null;
  try { apiKey = localStorage.getItem("shipsafe_api_key"); } catch (_) { /* ignore */ }

  async function request(path, { method = "GET", body } = {}) {
    const headers = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (apiKey) headers["X-API-Key"] = apiKey;
    const res = await fetch(base + path, {
      method, headers, body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.text();
    let data;
    try { data = text ? JSON.parse(text) : null; } catch (_) { data = text; }
    if (!res.ok) {
      const err = new Error(formatError(res.status, data));
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  function formatError(status, data) {
    if (data && Array.isArray(data.detail)) {
      return data.detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("\n");
    }
    if (data && data.detail) return `${status}: ${data.detail}`;
    return `${status}: ${typeof data === "string" ? data : JSON.stringify(data)}`;
  }

  return {
    base,
    health: () => request("/health"),
    modelInfo: () => request("/model-info"),
    predict: (payload) => request("/predict", { method: "POST", body: payload }),
    models: () => request("/models"),
    monitoring: () => request("/monitoring/latest"),
    summary: () => request("/predictions/summary"),
    diagnosis: () => request("/diagnosis"),
    reload: () => request("/reload", { method: "POST" }),
    rollback: (reason) => request("/rollback", { method: "POST", body: { reason, actor: "frontend" } }),
    notifyPreview: (requestId) => request(`/notify/preview/${requestId}`),
    notify: (payload) => request("/notify", { method: "POST", body: payload }),
    plot: (name) => `${base}/plots/${name}`,
  };
})();
