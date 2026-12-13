r"""
EXTRACTOR_VERSION = V.1
features.py  -  URL feature extraction (Person 2: feature analysis & extraction)

One extractor is used for EVERY source (Mendeley, PhiUSIIL, PhishTank/Tranco new data,
user-flagged URLs, URLs typed into the detector), so features are consistent.

Only the URL string is used (no page download / WHOIS), because:
  * the pre-computed content features in Mendeley / PhiUSIIL cannot be recomputed for
    new PhishTank URLs or user flags, and
  * a detector must answer before the page is opened.

Two feature "views":
  host : features of the hostname only (scheme, "www.", path, query are ignored)
  full : host features + path / query / scheme features

WHY TWO VIEWS - dataset artefact found in Person 1's data
  PhiUSIIL legitimate URLs and the Tranco legitimate URLs are 100% https and 100% bare
  domains (no path), while ~70% of phishing URLs have a path and many are http.
  A model on the "full" view can reach ~99% by learning "has a path / is http" - this is
  a property of how the data was collected, not of phishing.  The "host" view removes
  that shortcut and is the headline view in the evaluation.
"""
import math
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- lists
SUSPICIOUS_WORDS = [
    "login", "signin", "sign-in", "secure", "account", "update", "verify", "validation",
    "confirm", "banking", "bank", "wallet", "support", "service", "webscr", "password",
    "billing", "invoice", "recover", "unlock", "suspend", "alert", "authenticate",
    "security", "helpdesk", "payment",
]
BRANDS = [
    "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "amazon", "google",
    "facebook", "instagram", "whatsapp", "netflix", "linkedin", "dropbox", "docusign",
    "adobe", "ebay", "steam", "coinbase", "binance", "metamask", "dhl", "fedex", "usps",
    "chase", "wellsfargo", "bankofamerica", "citibank", "hsbc", "allegro", "naver",
]
# hosting / site-builder platforms that give anyone a free sub-domain
FREE_HOSTS = [
    "firebaseapp.com", "web.app", "weebly.com", "blogspot.com", "wixsite.com",
    "github.io", "netlify.app", "vercel.app", "000webhostapp.com", "bolt.host",
    "pages.dev", "workers.dev", "glitch.me", "herokuapp.com", "godaddysites.com",
    "webflow.io", "myshopify.com", "square.site", "carrd.co", "yolasite.com",
    "wordpress.com", "sites.google.com", "forms.gle", "typedream.app", "framer.app",
    "lima-city.de", "xsph.ru", "ukit.me", "jimdofree.com", "repl.co", "onrender.com",
]
RISKY_TLDS = {
    "top", "xyz", "tk", "gq", "ml", "cf", "ga", "icu", "cfd", "sbs", "click", "buzz",
    "cyou", "rest", "bond", "monster", "quest", "support", "live", "link", "shop",
    "work", "vip", "cc", "pw", "ru", "site", "online", "store", "site", "life",
}
COMMON_TLDS = {"com", "org", "net", "edu", "gov"}
SLD_SET = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go", "gob", "nom", "ltd", "plc"}
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "cutt.ly", "rb.gy", "shorturl.at"}
SUSPICIOUS_EXT = (".php", ".exe", ".zip", ".apk", ".scr", ".js", ".html", ".htm")

IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
HEXIP = re.compile(r"^(0x[0-9a-f]+)(\.0x[0-9a-f]+)*$", re.I)
DECIP = re.compile(r"^\d{8,10}$")
VOWELS = set("aeiou")


# ----------------------------------------------------------------------------- helpers
def entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def longest_run(s, pred):
    best = cur = 0
    for ch in s:
        if pred(ch):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def split_url(url):
    """-> (host, path, query, scheme, has_userinfo, has_port, has_fragment)  all lower-cased host."""
    url = str(url).strip()
    if "://" not in url:
        url = "http://" + url
    try:
        p = urlsplit(url)
        netloc = p.netloc.lower()
    except ValueError:
        return "", "", "", "", False, False, False
    has_user = "@" in netloc
    netloc = netloc.split("@")[-1]
    has_port = False
    if not netloc.startswith("["):
        if ":" in netloc:
            host, port = netloc.rsplit(":", 1)
            has_port = port not in ("", "80", "443")
            netloc = host
    host = netloc.strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host, p.path, p.query, p.scheme.lower(), has_user, has_port, bool(p.fragment)


def split_host(host):
    """Approximate registered-domain split (no public-suffix list offline).
    -> (subdomain_labels, registered_domain, suffix)"""
    labels = [l for l in host.split(".") if l]
    if len(labels) < 2:
        return [], host, ""
    tld = labels[-1]
    if len(labels) >= 3 and len(tld) == 2 and labels[-2] in SLD_SET:
        return labels[:-3], ".".join(labels[-3:]), ".".join(labels[-2:])
    return labels[:-2], ".".join(labels[-2:]), tld


def is_ip(host):
    return bool(IPV4.match(host) or HEXIP.match(host) or DECIP.match(host) or host.startswith("["))


def brand_impersonation(host, reg):
    """A well-known brand name appears in the host, but the registered domain is not that
    brand's own (own = 'paypal.com', 'google.co.uk' ... i.e. starts with '<brand>.')."""
    present = [b for b in BRANDS if b in host]
    return bool(present) and not any(reg.startswith(b + ".") for b in present)


def is_free_host(host):
    return any(host == d or host.endswith("." + d) for d in FREE_HOSTS)


# ----------------------------------------------------------------------------- features
def host_features(host, has_user, has_port, tld_vocab):
    subs, reg, suffix = split_host(host)
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    sld = reg.split(".")[0] if reg else host           # first label of registered domain
    letters = [c for c in host if c.isalpha()]
    digits = sum(c.isdigit() for c in host)
    f = {
        "h_len": len(host),
        "h_dots": host.count("."),
        "h_hyphens": host.count("-"),
        "h_digits": digits,
        "h_digit_ratio": digits / max(len(host), 1),
        "h_n_subdomains": len(subs),
        "h_sub_len": sum(len(s) for s in subs) + max(len(subs) - 1, 0),
        "h_longest_label": max((len(l) for l in host.split(".")), default=0),
        "h_is_ip": int(is_ip(host)),
        "h_has_punycode": int("xn--" in host),
        "h_has_at": int(has_user),
        "h_nonstd_port": int(has_port),
        "h_entropy": entropy(host),
        "h_sld_len": len(sld),
        "h_sld_hyphens": sld.count("-"),
        "h_sld_digits": sum(c.isdigit() for c in sld),
        "h_sld_entropy": entropy(sld),
        "h_vowel_ratio": sum(c in VOWELS for c in letters) / max(len(letters), 1),
        "h_max_consonant_run": longest_run(sld, lambda c: c.isalpha() and c not in VOWELS),
        "h_max_digit_run": longest_run(host, str.isdigit),
        "h_letter_digit_switches": sum(1 for a, b in zip(host, host[1:]) if (a.isalpha() and b.isdigit()) or (a.isdigit() and b.isalpha())),
        "h_susp_words": sum(w in host for w in SUSPICIOUS_WORDS),
        "h_brand_impersonation": int(brand_impersonation(host, reg)),
        "h_free_host": int(is_free_host(host)),
        "h_shortener": int(host in SHORTENERS),
        "h_tld_len": len(tld),
        "h_tld_common": int(tld in COMMON_TLDS),
        "h_tld_risky": int(tld in RISKY_TLDS),
        "h_two_part_suffix": int("." in suffix),
    }
    for t in tld_vocab:
        f[f"tld_{t}"] = int(tld == t)
    return f


def path_features(path, query, scheme, has_frag):
    url_tail = path + ("?" + query if query else "")
    segs = [s for s in path.split("/") if s]
    return {
        "u_is_https": int(scheme == "https"),
        "u_has_path": int(len(segs) > 0),
        "u_has_query": int(bool(query)),
        "u_has_fragment": int(has_frag),
        "u_path_len": len(path),
        "u_query_len": len(query),
        "u_n_segments": len(segs),
        "u_longest_segment": max((len(s) for s in segs), default=0),
        "u_path_dots": path.count("."),
        "u_path_hyphens": path.count("-"),
        "u_path_digits": sum(c.isdigit() for c in path),
        "u_n_params": query.count("&") + (1 if query else 0),
        "u_special_chars": sum(url_tail.count(c) for c in "%=&_~!$*+"),
        "u_pct_encoded": url_tail.count("%"),
        "u_double_slash_path": int("//" in path),
        "u_http_in_path": int("http" in url_tail.lower()),
        "u_susp_ext": int(path.lower().endswith(SUSPICIOUS_EXT)),
        "u_susp_words": sum(w in url_tail.lower() for w in SUSPICIOUS_WORDS),
        "u_brand_in_path": int(any(b in url_tail.lower() for b in BRANDS)),
        "u_path_entropy": entropy(url_tail),
    }


def extract(url, view="host", tld_vocab=()):
    host, path, query, scheme, has_user, has_port, has_frag = split_url(url)
    f = host_features(host, has_user, has_port, tld_vocab)
    if view == "full":
        f.update(path_features(path, query, scheme, has_frag))
        """modified. 'len(str(url))', existed code , may fall into data trap easily"""
        f["u_url_len"] = len(host) + len(path) + len(query) 
    return f


def build_matrix(urls, view="host", tld_vocab=()):
    rows = [extract(u, view, tld_vocab) for u in urls]
    return pd.DataFrame(rows).astype(np.float32)


def fit_tld_vocab(urls, top_n=25):
    """Most frequent TLDs in the BASE TRAINING URLs (label-free). Saved with the model."""
    c = Counter()
    for u in urls:
        host = split_url(u)[0]
        if "." in host:
            c[host.rsplit(".", 1)[-1]] += 1
    return [t for t, _ in c.most_common(top_n)]


# human-readable reasons shown to users by the detector (rule-based, not model-internal)
def explain(url, tld_vocab=()):
    host, path, query, scheme, has_user, has_port, _ = split_url(url)
    subs, reg, _ = split_host(host)
    sld = reg.split(".")[0] if reg else host
    why = []
    if is_ip(host):
        why.append("The address is a raw IP number instead of a domain name")
    if has_user:
        why.append("The link contains '@', which can hide the real destination")
    if "xn--" in host:
        why.append("The domain uses punycode (can imitate look-alike characters)")
    if is_free_host(host):
        why.append("Hosted on a free site-builder / hosting platform that anyone can use")
    if brand_impersonation(host, reg):
        why.append("A well-known brand name appears in the address but the site is not that brand's domain")
    if sum(w in host for w in SUSPICIOUS_WORDS) >= 1:
        why.append("The domain contains words like 'login', 'secure' or 'verify'")
    if len(subs) >= 3:
        why.append(f"Unusually many sub-domains ({len(subs)})")
    if host.count("-") >= 3:
        why.append("Many hyphens in the domain name")
    if host.rsplit(".", 1)[-1] in RISKY_TLDS:
        why.append(f"Uses a top-level domain (.{host.rsplit('.', 1)[-1]}) that is frequently abused")
    if sum(c.isdigit() for c in sld) >= 3:
        why.append("Domain name contains several digits")
    if has_port:
        why.append("Uses a non-standard port")
    if scheme == "http":
        why.append("Connection is not encrypted (http)")
    if len(path) + len(query) > 80:
        why.append("Very long path/query string")
    return why
