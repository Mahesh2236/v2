function normalizeApiBase(raw) {
  const val = (raw || "http://localhost:8000").trim().replace(/\/+$/, "");
  if (/^https?:\/\//i.test(val) || val.startsWith("/")) {
    return val;
  }
  const isLocal = val.startsWith("localhost") || val.startsWith("127.0.0.1");
  return `${isLocal ? "http" : "https"}://${val}`;
}

export const API_BASE = normalizeApiBase(import.meta.env.VITE_API_BASE_URL);

export function getWebSocketUrl(path) {
  const base = API_BASE || window.location.origin;
  const resolved = new URL(base, window.location.origin);
  resolved.protocol = resolved.protocol === "https:" ? "wss:" : "ws:";
  const basePath = resolved.pathname.replace(/\/+$/, "");
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  resolved.pathname = `${basePath}${cleanPath}`;
  resolved.search = "";
  resolved.hash = "";
  return resolved.toString();
}
