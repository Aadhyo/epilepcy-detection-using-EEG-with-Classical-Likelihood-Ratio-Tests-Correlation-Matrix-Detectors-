"""
Build a deliberately MESSY synthetic dataset and make sure the whole pipeline copes:
  * different sampling rates per class (200 vs 512 Hz)         -> resampling + confound warning
  * different channel naming conventions & channel order       -> canonicalisation (T3->T7 ...)
  * an extra non-EEG channel (ECG)                              -> dropped
  * two files per subject (manifest with a 'subject' column)    -> no subject leakage
  * a large artifact burst in one file                          -> window rejection
  * leave-one-subject-out CV                                    -> --n_outer 0
Run: python tests/test_robustness.py
"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, pyedflib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_synthetic_edf import make_subject, CH

rng = np.random.default_rng(7)
tmp = Path(tempfile.mkdtemp())
rows = []

def write(path, X, fs, names, extra_ecg=True):
    C = len(names) + (1 if extra_ecg else 0)
    w = pyedflib.EdfWriter(str(path), C, file_type=pyedflib.FILETYPE_EDFPLUS)
    hdr = [dict(label=n, dimension="uV", sample_frequency=fs, physical_min=-3200, physical_max=3200,
                digital_min=-32768, digital_max=32767, transducer="", prefilter="") for n in names]
    sig = [np.ascontiguousarray(X[i]) for i in range(len(names))]
    if extra_ecg:
        hdr.append(dict(label="ECG", dimension="mV", sample_frequency=fs, physical_min=-5, physical_max=5,
                        digital_min=-32768, digital_max=32767, transducer="", prefilter=""))
        sig.append(np.sin(2 * np.pi * 1.2 * np.arange(X.shape[1]) / fs))
    w.setSignalHeaders(hdr); w.writeSamples(sig); w.close()

old = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
for lab, cls, fs in [(0, "ctrl", 200), (1, "pat", 512)]:
    for s in range(8):
        for rec in range(2):                                        # two recordings per subject
            X = make_subject(lab, fs, 150, 0.8, rng)
            if lab == 1:
                names = [f"EEG {old.get(c, c).upper()}-LE" for c in CH]
                perm = rng.permutation(len(names)); X = X[perm]; names = [names[i] for i in perm]
            else:
                names = [old.get(c, c) for c in CH]
            if s == 0 and rec == 0:                                # artifact burst
                X[:, int(fs * 40): int(fs * 50)] += 3000
            f = tmp / f"{cls}_s{s:02d}_r{rec}.edf"
            write(f, X, fs, names)
            rows.append(dict(file=f.name, label="healthy" if lab == 0 else "epileptic", subject=f"{cls}{s}"))
pd.DataFrame(rows).to_csv(tmp / "manifest.csv", index=False)
cmd = [sys.executable, str(ROOT / "run_project.py"), "--data_dir", str(tmp), "--manifest", str(tmp / "manifest.csv"),
       "--out", str(tmp / "res"), "--n_outer", "0", "--n_perm", "0", "--n_boot", "50"]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-2500:]); print(r.stderr[-1500:])
assert r.returncode == 0, "pipeline crashed"
assert (tmp / "res" / "RESULTS.md").exists()
assert "sampling rates differ between classes" in r.stdout, "confound warning missing"
w = pd.read_csv(tmp / "res" / "windows_per_subject.csv")
assert len(w) == 16, f"expected 16 SUBJECTS (not 32 files), got {len(w)}"
print("\nROBUSTNESS TEST PASSED  (16 subjects from 32 files; results in", tmp / "res", ")")
