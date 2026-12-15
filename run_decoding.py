"""
Decode easy vs hard trials (median split on contrast) with temporal generalisation.
Saves one file per subject in figures/decoding, which the plotting scripts use.
"""
import numpy as np
import pandas as pd

from decoding import behaviour_path, decoding_dir, load_subject, subjects, temporal_generalisation_readouts

behaviour = pd.read_csv(behaviour_path, dtype={"sid": str})
decoding_dir.mkdir(parents=True, exist_ok=True)

for subject in subjects:
    MEG_data, times, metadata = load_subject(subject, behaviour)

    # easy = contrast above the subject's own median
    contrast = metadata["z_logc"]
    easy = (contrast > contrast.median()).astype(int).to_numpy()

    readouts = temporal_generalisation_readouts(MEG_data, easy)

    # save the readouts together with the behaviour we need later
    columns = ["staircase_number", "trial_number", "trial_global", "target_contrast", "z_logc", "correct", "pas", "aware"]
    np.savez(
        decoding_dir / f"{subject}.npz",
        times=times,
        strength=readouts,
        easy=easy,
        **{column: metadata[column].to_numpy() for column in columns}
    )
