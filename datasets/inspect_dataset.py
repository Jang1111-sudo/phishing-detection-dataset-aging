"""
Quick dataset inspection
"""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
import pandas as pd
#UCI 327 uses result, PhiUSIIL uses label, Mendeley uses status
LABEL_GUESSES = ["label", "status", "result", "class", "phishing", "type", "target"]
URL_GUESSES = ["url", "domain"]
DATE_GUESSES = ["date", "time", "timestamp", "year", "submission"]

#read any file type.
def load(path: Path) -> pd.DataFrame:
    #path.suffix gives the file extension, including the dot.
    ext = path.suffix.lower()
    #loading depends on the file extension
    if ext == ".arff":
        from scipy.io import arff
        #loadarff returns tuple of (data,metadata) -> metadata is thrown away
        data, _ = arff.loadarff(path)
        df = pd.DataFrame(data)
        #arff nominal values come in as bytes -> decode
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].str.decode("utf-8")
            try:
                df[c] = pd.to_numeric(df[c])
            except (ValueError, TypeError):
                pass
        return df
    if ext in (".xlsx",".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)

#search a dataset's column names for keywords
def find_cols(df, guesses):
    cols = []
    for c in df.columns:
        name = str(c).lower()
        if any(g in name for g in guesses):
            cols.append(c)
    return cols

def inspect(path: Path):
    print("=" * 70)
    print(f"FILE: {path}")
    print("=" * 70)
    df = load(path)
    print(f"Rows: {len(df):,} Columns: {df.shape[1] }")

    print("\nColumn (first 40):")
    print(" " + ", ".join(map(str,df.columns[:40])) + (" ..." if df.shape[1] > 40 else ""   ))

    #URL Columns
    #finding names containing "url" or "domain"
    url_cols = find_cols(df, URL_GUESSES)
    url_cols = [c for c in url_cols if not pd.api.types.is_numeric_dtype(df[c])]
    print(f"\nRaw URL / domain column: {url_cols if url_cols else 'NONE (features only)'}")
    if url_cols:
        print(" example:", df[url_cols[0]].dropna().astype(str).head(3).tolist())

    #Date Column
    date_cols = find_cols(df, DATE_GUESSES)
    print(f"Date / time column: {date_cols if date_cols else 'NONE'} <-- may be a feature (e.g. domain age), not a collection date")

    #Label Column
    label_cols = [c for c in df.columns if str(c).lower() in LABEL_GUESSES] or \
    find_cols(df, LABEL_GUESSES)
    #picking the last match. If nothing matched, it uses the dataset's last col, because labels are usually stored last
    label = label_cols[-1] if label_cols else df.columns[-1]
    print(f"\nLabel column (guessed): '{label}'  <- check this is right")
    vc = df[label].value_counts(dropna=False)
    #items() gives (value, count)
    for k,v in vc.items():
        print(f"  {k!s:>15}: {v:>9,}  ({v / len(df):.1%})")

    #Missing values == empty cell -> it can be a sign the URL is phishing, because phishing domains disappear quickly or hide their information
    miss = df.isna().sum()
    miss = miss[miss > 0]
    print(f"\nMissing values:{'none' if miss.empty else ''}")
    for c,n in miss.sort_values(ascending=False).head(10).items():
        print(f"  {c}: {n:,}")

    #Duplicates
    print(f"\nDuplicate full rows: {df.duplicated().sum():,}")
    if url_cols:
        print(f"Duplicate URLs: {df[url_cols[0]].duplicated().sum():,}")

    #Feature value style
    feats = [c for c in df.columns if c not in url_cols + [label]]
    num = df[feats].select_dtypes("number")
    if not num.empty:
        uniq = set()
        for c in num.columns[:50]:
            uniq.update(num[c].dropna().unique()[:5])
        small = uniq <={-1, 0, 1}
        print(f"\nNumeric features: {num.shape[1]} / {len(feats)}"
                               + ("   (values only -1/0/1 -> pre-encoded, cannot recompute from new URLs)" if small else ""))

    print()

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        #error case
        sys.exit(1)
    report = Path(__file__).resolve().parent / "inspection_report.txt"
    for p in sys.argv[1:]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            try:
                inspect(Path(p))
            except Exception as ex:
                print(f"FAILED to inspect {p}: {ex}\n")
        out = buf.getvalue()
        print(out)
        with open(report, "a", encoding="utf-8") as f:
            f.write(out)
    print(f"(saved to {report})")

if __name__ == "__main__":
    main()