r"""make_report.py - figures + markdown tables from results/*.csv"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from models import xgb_label

RES = Path(__file__).resolve().parent / "results"
LAB = {"RF": "Random Forest", "XGB": xgb_label()}

# Fig 1: update experiment (host view)
u = pd.read_csv(RES / "update_experiment_host.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for (m, s), g in u.groupby(["model", "strategy"]):
    st = "-" if s == "updated" else "--"
    ax[0].plot(g.period, g.f1, st, marker="o", label=f"{m} {s}")
    ax[1].plot(g.period, g.fpr, st, marker="o", label=f"{m} {s}")
ax[0].set_title("F1 on the next (unseen) quarter"); ax[1].set_title("False-positive rate")
for a in ax: a.tick_params(axis="x", rotation=45); a.grid(alpha=.3)
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(RES / "fig_static_vs_updated_host.png", dpi=150); plt.close(fig)

# Fig 2: shortcut artefact (in-distribution vs new data, two views)
rows = []
for v in ("host", "full"):
    d = pd.read_csv(RES / f"metrics_{v}.csv"); d = d[(d.subset == "all") & d.experiment.isin(["E1 in-distribution", "E3 static on new data"])]
    rows.append(d)
d = pd.concat(rows)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, met in enumerate(["f1", "fpr"]):
    p = d.pivot_table(index=["view", "model"], columns="experiment", values=met)
    p.plot.bar(ax=ax[i], rot=20); ax[i].set_title(met.upper()); ax[i].grid(alpha=.3, axis="y"); ax[i].set_xlabel("")
fig.tight_layout(); fig.savefig(RES / "fig_views_in_dist_vs_new.png", dpi=150); plt.close(fig)

# Markdown tables
def md(df): return df.to_markdown(index=False, floatfmt=".4f")
out = []
for v in ("host", "full"):
    d = pd.read_csv(RES / f"metrics_{v}.csv")
    out.append(f"### Metrics - {v} view\n")
    out.append(md(d[d.subset.isin(["all", "mendeley", "phiusiil"]) | d.experiment.str.startswith("E2")][["model", "experiment", "subset", "n", "accuracy", "precision", "recall", "f1", "fpr", "auc"]]))
    out.append("")
sm = u.groupby(["model", "strategy"])[["f1", "fpr", "precision", "recall", "accuracy"]].mean().reset_index()
out.append("### Static vs updated (host view), mean over quarters 2025Q2-2026Q4\n"); out.append(md(sm))
(RES / "tables.md").write_text("\n".join(out))
print("\n".join(out)[:200])
