// Shows a dismissible warning banner on pages the detector marks as phishing.
chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type !== "warn" || document.getElementById("phishing-guard-banner")) return;
  const r = msg.result;
  const high = r.risk === "high";

  const bar = document.createElement("div");
  bar.id = "phishing-guard-banner";
  bar.style.cssText =
    "position:fixed;top:0;left:0;right:0;z-index:2147483647;padding:12px 16px;" +
    "font:14px/1.4 system-ui,sans-serif;color:#fff;box-shadow:0 2px 8px rgba(0,0,0,.4);" +
    "background:" + (high ? "#b3261e" : "#c77700") + ";";

  const title = document.createElement("strong");
  title.textContent = (high ? "Warning: likely phishing site. " : "Caution: suspicious site. ");
  const text = document.createElement("span");
  text.textContent = r.warning + " (" + Math.round(r.probability * 100) + "% phishing score)";
  bar.append(title, text);

  if (r.reasons && r.reasons.length) {
    const ul = document.createElement("ul");
    ul.style.cssText = "margin:6px 0 0 18px;padding:0;";
    r.reasons.slice(0, 4).forEach((x) => { const li = document.createElement("li"); li.textContent = x; ul.append(li); });
    bar.append(ul);
  }
  const close = document.createElement("button");
  close.textContent = "Dismiss";
  close.style.cssText = "position:absolute;right:12px;top:10px;padding:4px 10px;cursor:pointer;";
  close.onclick = () => bar.remove();
  bar.append(close);
  document.documentElement.append(bar);
});
