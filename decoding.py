"""
Settings and functions used by all the decoding scripts
"""
from pathlib import Path
import warnings

import mne
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# numpy gives some false matmul warnings on mac
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

# paths
meg_dir = Path("data/meg")
behaviour_path = Path("behaviour_output/behaviour_trials.csv")
decoding_dir = Path("figures/decoding")

subjects = sorted(path.name[:4] for path in meg_dir.glob("*-epo.fif"))

# decoding settings
step = 2  # only use every 2nd sample (8 ms)
C = 1.0
ncv = 5
random_state = 42

# time windows for the searchlight
searchlight_windows = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.7)]


def load_subject(subject, behaviour):
    """Load the target epochs for one subject and add the behaviour to the metadata."""
    epochs_path = meg_dir / f"{subject}_filtered_0.1-40_fir_ICA-epo.fif"
    epochs = mne.read_epochs(epochs_path, preload=False, verbose=False)
    epochs = epochs['epoch_type == "target"'].load_data()
    epochs.pick("mag")
    epochs.drop_bad(dict(mag=4e-12), verbose=False)

    behaviour = behaviour[behaviour["sid"] == subject]
    behaviour = behaviour[["staircase_number", "trial_number", "trial_global", "correct", "pas", "keep", "z_logc"]]
    metadata = epochs.metadata.reset_index(drop=True).merge(
        behaviour,
        on=["staircase_number", "trial_number"],
        how="left"
    )

    # remove trials with very fast or slow responses
    keep = metadata["keep"].to_numpy(bool)
    MEG_data = epochs[keep].get_data()[:, :, ::step]
    metadata = metadata[keep].reset_index(drop=True)

    # PAS 1 is unaware, PAS 2-4 is aware
    metadata["aware"] = (metadata["pas"] >= 2).astype(int)

    return MEG_data, epochs.times[::step], metadata


def magnetometer_layout():
    """Sensor info, adjacency and the neighbours of each magnetometer (for the searchlight)."""
    epochs_path = meg_dir / f"{subjects[0]}_filtered_0.1-40_fir_ICA-epo.fif"
    info = mne.read_epochs(epochs_path, preload=False, verbose=False).info
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))

    adjacency, _ = mne.channels.find_ch_adjacency(info, "mag")

    neighbourhoods = []
    for sensor, row in enumerate(adjacency.toarray()):
        neighbourhoods.append(np.union1d([sensor], np.flatnonzero(row)))

    return info, adjacency, neighbourhoods


def make_kfold():
    return StratifiedKFold(ncv, shuffle=True, random_state=random_state)


def make_decoder(extra_steps=()):
    return Pipeline([
        *extra_steps,
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=1000))
    ])


def decoder_readout(X, y, decoder):
    """Project the test trials onto the decoder weights. X is trials x features."""
    readout = np.zeros(len(y))

    for train, test in make_kfold().split(X, y):
        decoder.fit(X[train], y[train])
        clf = decoder.named_steps["clf"]

        # leave out the intercept and scale the weights, otherwise the folds are not comparable
        readout[test] = (decoder.decision_function(X[test]) - clf.intercept_) / np.linalg.norm(clf.coef_)

    return (readout - readout.mean()) / readout.std()


def temporal_generalisation_readouts(MEG_data, y):
    """Same readout as above, but train on every time point and test on every time point.
    Returns trials x train time x test time."""
    n_trials, n_sensors, n_times = MEG_data.shape
    readouts = np.zeros((n_trials, n_times, n_times), dtype=np.float32)
    decoder = make_decoder()

    for train, test in make_kfold().split(MEG_data, y):
        for t in range(n_times):
            decoder.fit(MEG_data[train, :, t], y[train])
            scaler = decoder.named_steps["scaler"]
            clf = decoder.named_steps["clf"]
            weights = clf.coef_[0] / np.linalg.norm(clf.coef_)

            # scale the test trials with the training scaler and project all time points at once
            MEG_test = (MEG_data[test] - scaler.mean_[:, None]) / scaler.scale_[:, None]
            readouts[test, t] = np.einsum("nst,s->nt", MEG_test, weights)

    return (readouts - readouts.mean(axis=0)) / readouts.std(axis=0)


def cluster_test(data, times):
    """Cluster permutation test against 0, data is subjects x times.
    Returns start, end and p-value of each cluster."""
    t_threshold = stats.t.ppf(1 - 0.05 / 2, len(data) - 1)

    _, clusters, p_values, _ = mne.stats.permutation_cluster_1samp_test(
        data,
        threshold=t_threshold,
        n_permutations=10000,
        tail=0,
        seed=random_state,
        out_type="mask",
        verbose=False
    )

    results = []
    for cluster, p in zip(clusters, p_values):
        if isinstance(cluster, tuple):
            cluster = cluster[0]
        cluster_times = times[cluster]
        results.append((cluster_times[0], cluster_times[-1], p))

    return results
