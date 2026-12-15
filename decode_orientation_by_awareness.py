"""
Decode the orientation of the target at each time point, separately for aware and unaware trials.
The effect of contrast is regressed out inside the pipeline.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score

from decoding import behaviour_path, cluster_test, decoder_readout, load_subject, make_decoder, subjects


# from the course notebook (regress_out_effect_of_contrast_MVPA.ipynb)
class RegressOutContrast(BaseEstimator, TransformerMixin):

    def __init__(self, n_sensors):
        self.n_sensors = n_sensors

    def fit(self, X, y=None):

        # Separate MEG and contrast
        meg = X[:, :self.n_sensors]
        contrast = X[:, self.n_sensors]

        # Design matrix
        X_design = np.column_stack([
            np.ones(len(contrast)),
            contrast
        ])

        # Fit regression using TRAINING data only
        self.beta_ = np.linalg.lstsq(
            X_design,
            meg,
            rcond=None
        )[0]

        return self

    def transform(self, X):

        # Separate MEG and contrast
        meg = X[:, :self.n_sensors]
        contrast = X[:, self.n_sensors]

        # Design matrix for these trials
        X_design = np.column_stack([
            np.ones(len(contrast)),
            contrast
        ])

        # Remove contrast-related activity
        meg_hat = X_design @ self.beta_
        meg_residuals = meg - meg_hat

        return meg_residuals


def decode_orientation(MEG_data, orientation, contrast):
    """AUC at each time point."""
    n_trials, n_sensors, n_times = MEG_data.shape
    decoder = make_decoder(extra_steps=[("regress_out_contrast", RegressOutContrast(n_sensors=n_sensors))])

    auc = []
    for t in range(n_times):
        # contrast is added as an extra "sensor", which the first step in the pipeline removes again
        X_with_contrast = np.column_stack([
            MEG_data[:, :, t],
            contrast
        ])
        readout = decoder_readout(X_with_contrast, orientation, decoder)
        auc.append(roc_auc_score(orientation, readout))
    return auc


behaviour = pd.read_csv(behaviour_path, dtype={"sid": str})

auc_aware = []
auc_unaware = []
for subject in subjects:
    MEG_data, times, metadata = load_subject(subject, behaviour)
    orientation = (metadata["target_type"] == "stimulus_1").astype(int).to_numpy()
    contrast = metadata["z_logc"].to_numpy()

    aware = metadata["aware"].to_numpy() == 1
    unaware = ~aware

    auc_aware.append(decode_orientation(MEG_data[aware], orientation[aware], contrast[aware]))
    auc_unaware.append(decode_orientation(MEG_data[unaware], orientation[unaware], contrast[unaware]))

auc_aware = np.array(auc_aware)  # subjects x times
auc_unaware = np.array(auc_unaware)

# test against chance, and aware against unaware
clusters_aware = cluster_test(auc_aware - 0.5, times)
clusters_unaware = cluster_test(auc_unaware - 0.5, times)
clusters_difference = cluster_test(auc_aware - auc_unaware, times)


# Plot
fig, ax = plt.subplots(figsize=(7.5, 4.8))

lowest = 1
for auc, color, label in [(auc_aware, "#2a78d6", "Aware trials"), (auc_unaware, "#eb6834", "Unaware trials")]:
    mean = auc.mean(axis=0)
    sem = stats.sem(auc, axis=0)
    ax.fill_between(times, mean - sem, mean + sem, color=color, alpha=0.25, linewidth=0, zorder=2)
    ax.plot(times, mean, color=color, linewidth=2, zorder=3, label=label)
    lowest = min(lowest, (mean - sem).min())

# significant clusters below the curves
rows = [
    ("Aware vs chance", clusters_aware, "#2a78d6"),
    ("Unaware vs chance", clusters_unaware, "#eb6834"),
    ("Aware − unaware", clusters_difference, "#333333")
]
for i, (name, clusters, color) in enumerate(rows):
    y = lowest - 0.01 * (i + 1)
    ax.text(times[0] + 0.008, y, name, fontsize=7, color="#52514e", va="center")
    for start, end, p in clusters:
        if p < 0.05:
            ax.plot([start, end], [y, y], color=color, linewidth=4, solid_capstyle="butt")

# Aesthetics
ax.axhline(0.5, color="#7f7f7f", linewidth=0.8)
ax.axvline(0, color="#7f7f7f", linewidth=0.8, linestyle=":")
ax.set_ylim(bottom=lowest - 0.04)
ax.set_xlim(times[0], times[-1])
ax.set_xlabel("Time from stimulus onset (s)")
ax.set_ylabel("Orientation decoding (AUC)")
ax.set_title("Orientation decoding, contrast regressed out (mean ± SEM)", pad=26)

# remove top and right spines
for spine_label in ["top", "right"]:
    ax.spines[spine_label].set_visible(False)

ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
plt.tight_layout()
plt.savefig("figures/orientation_decoding_by_awareness_contrast_regressed.png", dpi=200)
