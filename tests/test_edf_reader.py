"""Validate our EDF reader against MNE-Python (independent implementation)."""
import sys, glob
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edf_reader import read_edf


def test_against_mne(folder):
    import mne
    mne.set_log_level("ERROR")
    files = sorted(glob.glob(str(Path(folder) / "**" / "*.edf"), recursive=True))
    assert files, "no EDF files found"
    for f in files:
        ours = read_edf(f)
        raw = mne.io.read_raw_edf(f, preload=True, verbose="ERROR")
        theirs = raw.get_data() * 1e6          # MNE returns volts
        X = np.stack([s.data for s in ours.signals])
        assert X.shape == theirs.shape, (X.shape, theirs.shape)
        err = np.max(np.abs(X - theirs))
        assert err < 1e-6, f"{f}: max abs diff {err}"
        assert abs(ours.signals[0].fs - raw.info["sfreq"]) < 1e-9
        print(f"OK {Path(f).name}: shape={X.shape}, fs={ours.signals[0].fs}, max|diff|={err:.2e} uV")


if __name__ == "__main__":
    test_against_mne(sys.argv[1] if len(sys.argv) > 1 else "synthetic_data")
