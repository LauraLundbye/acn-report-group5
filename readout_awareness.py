"""
Logistic regression of awareness on the strength readout at each time point
Run run_decoding.py first
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression

from decoding import cluster_test, decoding_dir, subjects

betas = []
for subject in subjects:
    data = np.load(decoding_dir / f"{subject}.npz")
    times = data["times"]
    aware = data["aware"]

    # the diagonal is where train time = test time
    readout = np.diagonal(data["strength"], axis1=1, axis2=2)

    betas_subject = []
    for t in range(len(times)):
        model = LogisticRegression(C=1e6)  # large C so there is basically no regularisation
        model.fit(readout[:, [t]], aware)
        betas_subject.append(model.coef_[0, 0])

    betas.append(betas_subject)

betas = np.array(betas)  # subjects x times

mean = betas.mean(axis=0)
sem = stats.sem(betas, axis=0)
clusters = cluster_test(betas, times)


# Plot
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.fill_between(times, mean - sem, mean + sem, color="#2a78d6", alpha=0.3, linewidth=0)
ax.plot(times, mean, color="#2a78d6", linewidth=2, label="Group mean ± SEM")

# significant clusters
label = "Group cluster, p < 0.05"
y = (mean - sem).min() - 0.04
for start, end, p in clusters:
    if p < 0.05:
        ax.plot([start, end], [y, y], color="#333333", linewidth=4, solid_capstyle="butt", label=label)
        label = None  # only one entry in the legend

# Aesthetics
ax.axhline(0, color="#7f7f7f", linewidth=0.8)
ax.axvline(0, color="#7f7f7f", linewidth=0.8, linestyle=":")
ax.set_xlabel("Time from stimulus onset (s)")
ax.set_ylabel("Readout beta (log-odds of awareness per SD)")
ax.set_xlim(times[0], times[-1])
ax.set_title("Awareness regressed on the strength readout", pad=26)

# remove top and right spines
for spine_label in ["top", "right"]:
    ax.spines[spine_label].set_visible(False)

ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
plt.tight_layout()
plt.savefig("figures/readout_awareness_regression.png", dpi=200)
