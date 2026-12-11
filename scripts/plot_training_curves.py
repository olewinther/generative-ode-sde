"""Validation ELBO vs epoch for the SDE (general parameterisation) and VDM runs."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
TRUE_LL = -2.9862  # expected log-likelihood on the validation set


def load(name, key="val"):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", f"{name}_history.csv"))))
    return np.array([float(r["epoch"]) for r in rows]), np.array([float(r[key]) for r in rows])


def running_mean(v, k=10):
    return np.convolve(v, np.ones(k) / k, mode="valid")


fig, ax = plt.subplots(figsize=(5, 3.2))
for name, label, color in [("sde", "General", "C0"), ("vdm", "VDM", "C1")]:
    e, v = load(name)
    ax.plot(e, v, color=color, alpha=0.25, lw=0.8)
    ax.plot(e[9:], running_mean(v), color=color, lw=1.8, label=f"{label} (validation)")
    e, v = load(name, "train")
    ax.plot(e[9:], running_mean(v), color=color, lw=1.4, ls="--", label=f"{label} (training)")
ax.axhline(TRUE_LL, color="k", ls="-", lw=1, label="True")
ax.set_ylim(-5.0, -2.8)
ax.set_xlabel("Epoch"); ax.set_ylabel("ELBO")
ax.legend(frameon=False, loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures", "training_curves.pdf"))
fig.savefig(os.path.join(ROOT, "figures", "training_curves.png"), dpi=150)
