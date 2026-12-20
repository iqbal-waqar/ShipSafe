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

  // Admin session token from POST /auth/login, kept for this browser tab only.
  let token = null;
  try { token = sessionStorage.getItem("shipsafe_token"); } catch (_) { /* ignore */ }
  const listeners = [];
  function setToken(t) {
    token = t;
    try { t ? sessionStorage.setItem("shipsafe_token", t) : sessionStorage.removeItem("shipsafe_token"); } catch (_) { /* ignore */ }
  }
  function onUnauthorized(fn) { listeners.push(fn); }

  async function request(path, { method = "GET", body } = {}) {
    const headers = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (apiKey) headers["X-API-Key"] = apiKey;
    if (token) headers["Authorization"] = `Bearer ${token}`;
    const res = await fetch(base + path, {
      method, headers, body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.text();
    let data;
    try { data = text ? JSON.parse(text) : null; } catch (_) { data = text; }
    if (res.status === 401 && !path.startsWith("/auth/")) {
      setToken(null);
      listeners.forEach((fn) => fn());
    }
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
    get token() { return token; },
    setToken,
    onUnauthorized,
    authStatus: () => request("/auth/status"),
    login: (username, password) => request("/auth/login", { method: "POST", body: { username, password } }),
    me: () => request("/auth/me"),
    // An iframe cannot send headers, so protected HTML is fetched with the token as raw text.
    fetchText: async (path) => {
      const headers = token ? { Authorization: `Bearer ${token}` } : {};
      const res = await fetch(base + path, { headers });
      if (!res.ok) throw new Error(`${res.status} loading ${path}`);
      return res.text();
    },
    health: () => request("/health"),
    modelInfo: () => request("/model-info"),
    predict: (payload) => request("/predict", { method: "POST", body: payload }),
    predictByHour: (payload) => request("/predict/by-hour", { method: "POST", body: payload }),
    explain: (payload) => request("/predict/explain", { method: "POST", body: payload }),
    weather: (time) => request(`/weather?time=${encodeURIComponent(time)}`),
    recordResult: (deliveryId, late) => request("/outcome", { method: "POST", body: { delivery_id: deliveryId, late } }),
    removePrediction: (id) => request(`/predictions/${encodeURIComponent(id)}`, { method: "DELETE" }),
    removeAllPredictions: () => request("/predictions", { method: "DELETE" }),
    pipeline: () => request("/pipeline"),
    models: () => request("/models"),
    monitoring: () => request("/monitoring/latest"),
    summary: () => request("/predictions/summary"),
    evaluation: () => request("/evaluation"),
    diagnosis: () => request("/diagnosis"),
    reload: () => request("/reload", { method: "POST" }),
    rollback: (reason) => request("/rollback", { method: "POST", body: { reason, actor: "frontend" } }),
    notifyPreview: (requestId) => request(`/notify/preview/${requestId}`),
    notify: (payload) => request("/notify", { method: "POST", body: payload }),
  };
})();
