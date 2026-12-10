"""Orchestration helpers: header summary, feature extraction over all files (with caching), feature families."""
import hashlib, json, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd

from edf_reader import read_edf
from preprocess import (PreprocConfig, BANDS, canon, common_channels, load_recording, _NON_EEG)
from features import extract_file_features


def header_summary(df):
    rows = []
    for _, r in df.iterrows():
        f = read_edf(r["path"], labels_only=True)
        eeg = [s for s in f.signals if not _NON_EEG.match(canon(s.label))]
        rows.append(dict(file=Path(r["path"]).name, subject=r["subject"], label=r["label"],
                         n_eeg_channels=len(eeg), fs=float(np.median([s.fs for s in eeg])),
                         minutes=round(f.duration_sec / 60, 2)))
    return pd.DataFrame(rows)


def _cache_key(df, cfg, channels):
    h = hashlib.md5()
    h.update(json.dumps(asdict(cfg), sort_keys=True, default=str).encode())
    h.update(json.dumps(list(channels)).encode())
    for p in df["path"]:
        st = Path(p).stat()
        h.update(f"{p}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:12]


def extract_all(df, cfg: PreprocConfig, cache_dir, verbose=True):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    channels, min_fs = common_channels(df["path"], cfg.channels)
    fs_target = min(cfg.fs_target, min_fs)
    if fs_target < cfg.fs_target:
        print(f"[warn] lowest sampling rate in the data is {min_fs} Hz -> using fs_target={fs_target}")
    cfg = PreprocConfig(**{**asdict(cfg), "fs_target": fs_target})
    # keep only bands that are representable below Nyquist (with a 5% margin)
    bands = tuple(b for b in cfg.bands if BANDS[b][1] < 0.95 * fs_target / 2)
    if bands != tuple(cfg.bands):
        print(f"[warn] dropping bands not representable at fs={fs_target}: {set(cfg.bands) - set(bands)}")
    cfg = PreprocConfig(**{**asdict(cfg), "bands": bands})

    key = _cache_key(df, cfg, channels)
    cpath = cache_dir / f"features_{key}.npz"
    if cpath.exists():
        z = np.load(cpath, allow_pickle=True)
        if verbose:
            print(f"[cache] loaded {cpath.name}")
        return {k: z[k] for k in z.files}, cfg

    rng = np.random.default_rng(cfg.seed)
    parts = {k: [] for k in ("S", "Z", "BP", "TMP", "start", "subject", "label", "fname")}
    rej = []
    t0 = time.time()
    for i, r in df.iterrows():
        X, fs = load_recording(r["path"], channels, cfg.fs_target)
        out = extract_file_features(X, fs, cfg, rng)
        if out is None:
            print(f"[warn] no valid windows in {Path(r['path']).name}")
            continue
        W = len(out["start"])
        for k in ("S", "Z", "BP", "TMP", "start"):
            parts[k].append(out[k])
        parts["subject"] += [r["subject"]] * W
        parts["label"] += [r["label"]] * W
        parts["fname"] += [Path(r["path"]).name] * W
        rej.append((Path(r["path"]).name, out["n_rejected"], out["n_total"]))
        if verbose:
            print(f"  [{i + 1}/{len(df)}] {Path(r['path']).name:30s} windows kept {W:4d} / {out['n_total']:4d}"
                  f"   ({time.time() - t0:.0f}s)")
    F = {k: (np.concatenate(v) if k in ("S", "Z", "BP", "TMP", "start") else np.array(v)) for k, v in parts.items()}
    F["label"] = F["label"].astype(int)
    F["channels"], F["bands"], F["fs"] = np.array(channels), np.array(cfg.bands), np.array(cfg.fs_target)
    F["reject"] = np.array(rej, dtype=object)
    np.savez_compressed(cpath, **F)
    return F, cfg


def build_families(F):
    """Feature vectors (one row per window) grouped by family.  Returns (vec_families, cov_families, slices)."""
    bands = [str(b) for b in F["bands"]]
    five = [b for b in bands if b != "broad"]
    bi = {b: i for i, b in enumerate(bands)}
    W = len(F["label"])
    vec, cov = {}, {}
    for b in bands:
        vec[f"corr_{b}"] = F["Z"][:, bi[b]].astype(np.float64)
        cov[f"cov_{b}"] = F["S"][:, bi[b]].reshape(W, -1).astype(np.float64)
    vec["corr_5bands"] = np.concatenate([F["Z"][:, bi[b]] for b in five], axis=1).astype(np.float64)
    BP = F["BP"][:, [bi[b] for b in five]].astype(np.float64) + 1e-12
    vec["bp_rel"] = np.log(BP / BP.sum(axis=1, keepdims=True)).reshape(W, -1)
    vec["bp_abs"] = np.log(BP).reshape(W, -1)
    vec["temporal"] = F["TMP"].reshape(W, -1).astype(np.float64)
    parts = ["corr_5bands", "bp_rel", "temporal"]
    vec["all_vec"] = np.concatenate([vec[p] for p in parts], axis=1)
    slices, o = {}, 0
    for p in parts:
        slices[p] = slice(o, o + vec[p].shape[1])
        o += vec[p].shape[1]
    return vec, cov, slices
