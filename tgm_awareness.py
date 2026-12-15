"""
Temporal generalisation plots: decoding of easy vs hard trials (left), and how well the
readout predicts awareness when contrast is also in the model (right)
Run run_decoding.py first
"""
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from decoding import decoding_dir, random_state, subjects

aucs = []
betas = []
for subject in subjects:
    data = np.load(decoding_dir / f"{subject}.npz")
    readouts = data["strength"]  # trials x train time x test time
    times = data["times"]
    easy = data["easy"]
    aware = data["aware"]
    contrast = data["z_logc"]

    auc_subject = np.zeros((len(times), len(times)))
    beta_subject = np.zeros((len(times), len(times)))

    for train_t in range(len(times)):
        for test_t in range(len(times)):
            readout = readouts[:, train_t, test_t]
            auc_subject[train_t, test_t] = roc_auc_score(easy, readout)

            # aware ~ readout + contrast
            X = np.column_stack([readout, contrast])
            model = LogisticRegression(C=1e6)  # large C so there is basically no regularisation
            model.fit(X, aware)
            beta_subject[train_t, test_t] = model.coef_[0, 0]

    aucs.append(auc_subject)
    betas.append(beta_subject)

aucs = np.array(aucs)  # subjects x train time x test time
betas = np.array(betas)


def significant_clusters(data):
    """2D cluster permutation test against 0. Returns a mask of the significant time points."""
    t_threshold = stats.t.ppf(0.975, len(data) - 1)
    _, clusters, p_values, _ = mne.stats.permutation_cluster_1samp_test(
        data,
        threshold=t_threshold,
        n_permutations=10000,
        tail=0,
        seed=random_state,
        out_type="mask",
        verbose=False
    )

    mask = np.zeros(data.shape[1:], dtype=bool)
    for cluster, p in zip(clusters, p_values):
        if p < 0.05:
            mask[cluster] = True
    return mask


def plot_tgm(ax, data, chance, title, colorbar_label):
    mean = data.mean(axis=0)
    mask = significant_clusters(data - chance)
    limit = np.abs(mean - chance).max()

    # transposed so train time is on the x-axis
    im = ax.imshow(
        mean.T,
        origin="lower",
        extent=[times[0], times[-1], times[0], times[-1]],
        cmap="RdBu_r",
        vmin=chance - limit,
        vmax=chance + limit,
        aspect="equal"
    )
    ax.contour(times, times, mask.T, levels=[0.5], colors="#0b0b0b", linewidths=1)

    # diagonal and stimulus onset
    ax.plot(times[[0, -1]], times[[0, -1]], color="#7f7f7f", linewidth=0.6, linestyle=":")
    ax.axvline(0, color="#7f7f7f", linewidth=0.6)
    ax.axhline(0, color="#7f7f7f", linewidth=0.6)

    ax.set_xlabel("Train time (s)")
    ax.set_ylabel("Test time (s)")
    ax.set_title(f"{title}\n(outline: cluster p < .05)")
    plt.colorbar(im, ax=ax, label=colorbar_label, shrink=0.8)


# Plot
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
plot_tgm(axes[0], aucs, 0.5, "Easy vs hard decoding (AUC)", "AUC")
plot_tgm(axes[1], betas, 0, "Readout beta: aware ~ readout + log contrast", "log-odds of awareness per SD")

fig.suptitle("Temporal generalisation of the stimulus-strength decoder (group mean)")
plt.tight_layout()
plt.savefig("figures/tgm_strength_awareness.png", dpi=200)
