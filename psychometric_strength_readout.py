"""
Does the strength readout follow accuracy like a psychometric function?
Run run_decoding.py first
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

from decoding import decoding_dir, subjects

n_bins = 10
tmin, tmax = 0.0, 0.6


def psychometric(x, alpha, beta):
    # starts at 0.5 because it is a 2AFC task
    return 0.5 + 0.5 * stats.norm.cdf((x - alpha) / beta)


trials = []
for subject in subjects:
    data = np.load(decoding_dir / f"{subject}.npz")

    # the diagonal is where train time = test time, averaged over the time window
    time_idx = (data["times"] >= tmin) & (data["times"] <= tmax)
    readout = np.diagonal(data["strength"], axis1=1, axis2=2)[:, time_idx].mean(axis=1)

    # contrast deciles for this subject. Many trials have the same contrast, so we use the rank
    contrast_rank = pd.Series(data["target_contrast"]).rank(method="first")
    decile = pd.qcut(contrast_rank, n_bins, labels=False) + 1

    trials.append(pd.DataFrame({
        "subject": subject,
        "decile": decile,
        "correct": data["correct"],
        "readout": readout
    }))

trials = pd.concat(trials)

# average within subjects first and then across subjects
subject_means = trials.groupby(["decile", "subject"])[["readout", "correct"]].mean()
group = subject_means.groupby("decile").agg(
    readout=("readout", "mean"),
    readout_sem=("readout", "sem"),
    accuracy=("correct", "mean"),
    accuracy_sem=("correct", "sem")
)

# fit the psychometric function to the 10 group means
(alpha, beta), _ = optimize.curve_fit(
    psychometric,
    group["readout"],
    group["accuracy"],
    p0=[0, group["readout"].std()],
    bounds=([-np.inf, 1e-3], [np.inf, np.inf])  # beta has to be positive
)
r = stats.pearsonr(group["readout"], group["accuracy"])[0]


# Plot
fig, ax = plt.subplots(figsize=(6.2, 4.8))

x = np.linspace(group["readout"].min() - 0.1, group["readout"].max() + 0.1, 200)
ax.plot(
    x,
    psychometric(x, alpha, beta),
    color="#52514e",
    linestyle="--",
    label=f"Psychometric fit (α = {alpha:+.2f}, β = {beta:.2f})"
)
ax.errorbar(
    group["readout"],
    group["accuracy"],
    xerr=group["readout_sem"],
    yerr=group["accuracy_sem"],
    fmt="none",
    ecolor="#a6a6a6",
    linewidth=1
)
points = ax.scatter(
    group["readout"],
    group["accuracy"],
    c=group.index,
    cmap="Blues",
    s=60,
    edgecolor="#0b0b0b",
    linewidth=0.6,
    label="Mean across participants ± SEM"
)
fig.colorbar(points, ax=ax, label="Contrast decile (within participant)")

# Aesthetics
ax.set_xlabel("Mean stimulus-strength readout, 0-0.6 s (z)")
ax.set_ylabel("Proportion correct")
ax.set_title(f"Strength readout across contrast, r = {r:+.2f}")

# remove top and right spines
for spine_label in ["top", "right"]:
    ax.spines[spine_label].set_visible(False)

ax.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig("figures/strength_readout_psychometric.png", dpi=200)
