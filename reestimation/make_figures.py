"""Figure for the frontier-market copula study (reads results/results.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.loads(Path("results/results.json").read_text(encoding="utf-8"))
out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
K = ["MERVAL", "CROBEX", "VNI", "MASI", "MSM30"]; names = [k.replace("VNI", "VN-Index") for k in K]; y = np.arange(len(K))[::-1]
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)


def points(a, get, shift, color, label):
    v = np.array([get(k) for k in K])
    a.hlines(y + shift, v[:, 1], v[:, 2], color=color, lw=2); a.plot(v[:, 0], y + shift, "o", color=color, ms=5, label=label)


points(ax[0], lambda k: [R["kendall"][k]["all"], *R["ci"][k]["all"]["tau"]], 0, "#1D4F91", None)
ax[0].set_title("Kendall's tau with the S&P 500, 95% intervals"); ax[0].set_yticks(y, names)
J = R["joint"]; ax[1].barh(y, [J[k]["all"]["low"] for k in K], color="#C23B22", alpha=.85, height=.5, label="Observed")
for m, c in (("Gaussian", "0.45"), ("Student-t", "#1D4F91"), ("Rot-BB7", "#9A6A10")):
    ax[1].plot([J[k]["all"][m]["low"] for k in K], y, "|", ms=20, mew=2.6, color=c, label=m)
ax[1].axvline(J[K[0]]["all"]["independent"], color="0.1", ls="--", lw=1, label="Independent")
ax[1].set_title("Sessions with both series in their lowest 5%"); ax[1].legend(frameon=False, loc="lower right", fontsize=8, markerscale=.4)
for g, s, c, l in (("pre", .22, "0.55", "2014–2019"), ("covid", 0, "#C23B22", "2020–2021"), ("post", -.22, "#1D4F91", "2022–2024")):
    points(ax[2], lambda k: [R["copula"][k][g]["Student-t"]["lower"], *R["ci"][k][g]["lambda_t"]], s, c, l)
ax[2].set_title("Student-t tail coefficient by period"); ax[2].legend(frameon=False, loc="lower right", fontsize=8)
for a in ax:
    a.axvline(0, color="0.3", lw=.8); a.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(out / "fig1_dependence_tails_periods.png", dpi=170)
