// Where the local detector API (ml/api.py) is running.
const API_BASE = "http://127.0.0.1:8765";

// Pages we never send to the detector (browser pages, local files, private networks).
function shouldSkip(urlString) {
  let u;
  try { u = new URL(urlString); } catch { return true; }
  if (u.protocol !== "http:" && u.protocol !== "https:") return true;
  const h = u.hostname;
  return (
    h === "localhost" || h.endsWith(".local") ||
    /^127\./.test(h) || /^10\./.test(h) || /^192\.168\./.test(h) ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(h)
  );
}
