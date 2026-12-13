// Service worker: checks each page you open and shows a toolbar badge.
// High-risk pages also get a warning banner (content.js).
importScripts("config.js");

const COLORS = { high: "#b3261e", medium: "#c77700", ok: "#1b7a3d", off: "#777777" };
const cache = new Map();                       // url -> result (this browser session)

async function check(url) {
  if (cache.has(url)) return cache.get(url);
  const resp = await fetch(`${API_BASE}/check`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
  if (!resp.ok) throw new Error("API " + resp.status);
  const result = await resp.json();
  if (cache.size > 500) cache.clear();
  cache.set(url, result);
  return result;
}

function badge(tabId, text, color, title) {
  chrome.action.setBadgeText({ tabId, text });
  chrome.action.setBadgeBackgroundColor({ tabId, color });
  chrome.action.setTitle({ tabId, title });
}

async function handleTab(tabId, url, allowBanner) {
  if (!url || shouldSkip(url)) { chrome.action.setBadgeText({ tabId, text: "" }); return; }
  try {
    const r = await check(url);
    if (r.verdict === "phishing") {
      const high = r.risk === "high";
      badge(tabId, high ? "!!" : "!", high ? COLORS.high : COLORS.medium,
            `Phishing Guard: ${r.verdict} (${Math.round(r.probability * 100)}%)`);
      if (allowBanner) chrome.tabs.sendMessage(tabId, { type: "warn", result: r }).catch(() => {});
    } else if (r.verdict === "legitimate") {
      badge(tabId, "OK", COLORS.ok, `Phishing Guard: looks legitimate (${Math.round((r.probability ?? 0) * 100)}% phishing score)`);
    } else {
      chrome.action.setBadgeText({ tabId, text: "" });
    }
  } catch (e) {
    badge(tabId, "?", COLORS.off, "Phishing Guard: detector offline - start it with: python ml/api.py");
  }
}

// URL changed or page finished loading
chrome.tabs.onUpdated.addListener((tabId, info, tab) => {
  if (info.url) handleTab(tabId, info.url, false);                 // badge as soon as the address changes
  if (info.status === "complete") handleTab(tabId, tab.url, true); // banner once the page is ready
});
// switching tabs
chrome.tabs.onActivated.addListener(async ({ tabId }) => {
  const tab = await chrome.tabs.get(tabId);
  handleTab(tabId, tab.url, false);
});
