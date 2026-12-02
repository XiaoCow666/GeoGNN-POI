/* API client helper with cookie/token auth and JSON error handling */

window.GeoAPI = (() => {
  async function request(url, options = {}) {
    const opts = {
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    };
    const resp = await fetch(url, opts);
    let data = {};
    try {
      data = await resp.json();
    } catch (_) {
      data = {};
    }
    if (!resp.ok) {
      throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
    }
    return data;
  }

  return {
    me: () => request("/api/auth/me"),
    login: (username, password) =>
      request("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ username, password }),
      }),
    register: (username, password) =>
      request("/api/auth/register", {
        method: "POST",
        body: JSON.stringify({ username, password }),
      }),
    logout: () => request("/api/auth/logout", { method: "POST" }),

    overview: () => request("/api/overview"),
    metrics: () => request("/api/metrics"),
    sampleUsers: (region = "all", limit = 60) =>
      request(`/api/users/sample?region=${encodeURIComponent(region)}&limit=${limit}`),
    trajectory: (userIdx) => request(`/api/user/${userIdx}/trajectory`),
    mapPois: (limit = 2400) => request(`/api/map/pois?limit=${limit}`),
    searchPois: (q = "", region = "all", limit = 80) =>
      request(`/api/pois/search?q=${encodeURIComponent(q)}&region=${encodeURIComponent(region)}&limit=${limit}`),

    recommend: (payload) =>
      request("/api/recommend", {
        method: "POST",
        body: JSON.stringify(payload),
      }),

    listPreferences: () => request("/api/preferences"),
    addPreference: (poi_idx, pref_type, note = "") =>
      request("/api/preferences", {
        method: "POST",
        body: JSON.stringify({ poi_idx, pref_type, note }),
      }),
    deletePreference: (prefId) =>
      request(`/api/preferences/${prefId}`, { method: "DELETE" }),

    listHistory: () => request("/api/history"),
    getHistoryDetail: (logId) => request(`/api/history/${logId}`),
    deleteHistoryItem: (logId) =>
      request(`/api/history/${logId}`, { method: "DELETE" }),
    clearHistory: () => request("/api/history", { method: "DELETE" }),
  };
})();
