# Phishing Guard - live predictions in the browser

```
 Chrome extension  --(URL only, http://127.0.0.1:8765)-->  ml/api.py  -->  detector.py -> models/current
   badge, popup,                                              |
   warning banner  <------------ verdict, score, reasons -----+
   "Report" button ---> /report ---> flagging/flags.db (pending) -> verify_flags.py -> retrain.py -> new model
                                                                   (api.py reloads it automatically)
```

## Setup (once, on YOUR computer - not Colab)
1. Train first (Colab notebook cells 3-4) and copy the finished `ml/models/` folder next to the code on your computer.
   The API needs `ml/models/static_host/` (it promotes the better model to `ml/models/current/` on first start).
2. `pip install pandas numpy scikit-learn xgboost joblib`
3. Optional but recommended: keep `Collector/data/raw/tranco/*.csv.zip` in place - it enables the popular-sites allow-list.

## Run
1. `cd ml && python api.py`   (leave this window open)  -> "listening on http://127.0.0.1:8765"
2. Chrome -> `chrome://extensions` -> turn on **Developer mode** -> **Load unpacked** -> choose the `ml/extension` folder.
3. Pin the extension (puzzle icon -> pin). Browse normally.

## What you will see
| Badge | Meaning |
|---|---|
| green `OK` | looks legitimate |
| orange `!` | medium-risk phishing - popup + banner warn you |
| red `!!` | high-risk phishing - banner appears on the page |
| grey `?` | `api.py` is not running |
| none | page not checked (chrome://, localhost, private network, non-http) |

Click the icon for the score bar, reasons and the **Report this site** button.

## Test it safely
Open any normal site (should be green). For a phishing-looking test, check the address
`http://allegrolokalnie.idealdash231.cfd/yooitl` with `python detector.py "<url>"` or the popup
(do NOT enter data on real phishing pages).

## Privacy & limits (say this in the paper)
* Every public page URL you visit is sent to the local API on your own machine; nothing is sent elsewhere.
  If the API were ever hosted remotely, visited URLs would leave the device - a real privacy cost.
* Only the URL text is analysed (no page content), so look-alike pages on clean-looking domains can be missed.
* The host-only model still has roughly 15% false positives on new legitimate sites; very popular sites are covered by the allow-list.
* Chrome (Manifest V3) tested for syntax only here; load it once and tell me if anything misbehaves.
