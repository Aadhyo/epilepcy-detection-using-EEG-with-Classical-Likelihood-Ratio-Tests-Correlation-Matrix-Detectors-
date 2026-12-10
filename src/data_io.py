"""
File discovery, label assignment and subject IDs.

Labels (0 = healthy, 1 = epileptic) are resolved in this order:
  1. a manifest CSV with columns  file,label[,subject]   (most explicit; recommended)
  2. regular expressions applied to the relative path (folder + file name)

Subject IDs matter a lot: windows from one person are strongly dependent, so
cross-validation MUST split by subject, never by window.  If several recordings
belong to the same person, give a `subject` column or a --subject_regex.
"""
import re
from pathlib import Path
import pandas as pd

HEALTHY_RE = r"(healthy|control|normal|non[-_ ]?epi|\bhc\b|\bnc\b|\bh\d)"
EPILEPTIC_RE = r"(epilep|seiz|patient|\bpt\b|\bep\b|interictal|\be\d)"


def discover(data_dir, manifest=None, healthy_regex=HEALTHY_RE, epileptic_regex=EPILEPTIC_RE,
             subject_regex=None) -> pd.DataFrame:
    root = Path(data_dir)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".edf")
    if not files:
        raise FileNotFoundError(f"No .edf files under {root}")

    if manifest:
        m = pd.read_csv(manifest)
        need = {"file", "label"}
        if not need.issubset(m.columns):
            raise ValueError(f"manifest needs columns {need}; found {list(m.columns)}")
        lab_map = {"healthy": 0, "control": 0, "0": 0, "epileptic": 1, "epilepsy": 1, "patient": 1, "1": 1}
        rows = []
        for _, r in m.iterrows():
            cand = [p for p in files if p.name == Path(str(r["file"])).name or str(p).endswith(str(r["file"]))]
            if len(cand) != 1:
                raise ValueError(f"manifest file '{r['file']}' matched {len(cand)} files")
            lab = lab_map[str(r["label"]).strip().lower()]
            subj = str(r["subject"]) if "subject" in m.columns and pd.notna(r.get("subject")) else cand[0].stem
            rows.append((cand[0], lab, subj))
        df = pd.DataFrame(rows, columns=["path", "label", "subject"])
    else:
        h, e = re.compile(healthy_regex, re.I), re.compile(epileptic_regex, re.I)
        rows, bad = [], []
        for p in files:
            rel = str(p.relative_to(root))
            ish, ise = bool(h.search(rel)), bool(e.search(rel))
            if ish == ise:                      # both or neither -> ambiguous
                bad.append(rel)
                continue
            if subject_regex:
                mm = re.search(subject_regex, p.stem)
                subj = mm.group(1 if mm.groups() else 0) if mm else p.stem
            else:
                subj = p.stem
            rows.append((p, 0 if ish else 1, subj))
        if bad:
            raise ValueError(
                "Could not decide the label of these files from their path (matched both or neither "
                "regex). Provide --manifest, or --healthy_regex/--epileptic_regex:\n  " + "\n  ".join(bad[:15]))
        df = pd.DataFrame(rows, columns=["path", "label", "subject"])

    # a subject must have exactly one label
    clash = df.groupby("subject")["label"].nunique()
    if (clash > 1).any():
        raise ValueError(f"Subjects with conflicting labels: {list(clash[clash > 1].index)}")
    df["path"] = df["path"].astype(str)
    return df.reset_index(drop=True)
