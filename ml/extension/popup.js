const $ = (id) => document.getElementById(id);
const COLORS = { high: "#b3261e", medium: "#c77700", ok: "#1b7a3d", off: "#777777" };

function paint(color) { $("head").style.background = color; $("bar").style.background = color; }

(async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = tab && tab.url;
  $("url").textContent = url || "";
  if (!url || shouldSkip(url)) {
    $("verdict").textContent = "Not checked";
    $("sub").textContent = "Only public http(s) pages are checked.";
    return;
  }
  try {
    const resp = await fetch(`${API_BASE}/check`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }),
    });
    const r = await resp.json();
    if (!resp.ok) throw new Error(r.error || "error");
    const p = r.probability == null ? 0 : r.probability;
    const color = r.verdict === "phishing" ? (r.risk === "high" ? COLORS.high : COLORS.medium) : COLORS.ok;
    paint(color);
    $("verdict").textContent = r.verdict === "phishing" ? "Likely phishing" : "Looks legitimate";
    $("sub").textContent = `Phishing score: ${Math.round(p * 100)}%  (risk: ${r.risk})`;
    $("bar").style.width = Math.round(p * 100) + "%";
    $("warn").textContent = r.warning;
    (r.reasons || []).forEach((x) => { const li = document.createElement("li"); li.textContent = x; $("reasons").append(li); });
    if (r.note) { const n = document.createElement("div"); n.style.cssText = "font-size:11px;color:#777"; n.textContent = r.note; $("body").insertBefore(n, $("report")); }
    $("model").textContent = "Model: " + (r.model || "popular-site rule");
    $("report").hidden = false;
    $("report").onclick = async () => {
      $("report").disabled = true;
      try {
        const rr = await fetch(`${API_BASE}/report`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }),
        });
        const j = await rr.json();
        $("msg").textContent = j.ok ? (j.new ? "Thanks! Reported - it will be verified before it is used for training." : "This site was already reported.") : (j.error || "Could not report.");
      } catch { $("msg").textContent = "Could not reach the detector."; }
    };
  } catch (e) {
    paint(COLORS.off);
    $("verdict").textContent = "Detector offline";
    $("sub").textContent = "Start it with:  python ml/api.py";
  }
})();
