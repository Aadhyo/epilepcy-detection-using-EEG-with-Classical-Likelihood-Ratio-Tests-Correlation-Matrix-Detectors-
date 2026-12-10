"""
Minimal, dependency-free EDF / EDF+ reader.

Why write our own?  Many clinical EDF files have slightly malformed headers
(bad dates, wrong record counts) that make heavier libraries refuse to open
them.  The EDF format is simple enough to parse directly, and we validate this
reader against MNE-Python in tests/test_edf_reader.py.

EDF layout (https://www.edfplus.info/specs/edf.html):
    256-byte fixed header + 256 bytes per signal, then data records.
    Each data record holds, for every signal in order, `nsamp[i]` int16 samples.
    physical = (digital - dig_min) * (phys_max - phys_min) / (dig_max - dig_min) + phys_min
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class EDFSignal:
    label: str
    fs: float            # sampling frequency (Hz)
    data: np.ndarray     # float64, in microvolts when the unit is V/mV/uV
    unit: str


@dataclass
class EDFFile:
    path: str
    n_records: int
    record_duration: float
    start_date: str
    start_time: str
    patient_id: str
    recording_id: str
    signals: list        # list[EDFSignal]; annotation channels are dropped

    @property
    def duration_sec(self) -> float:
        return self.n_records * self.record_duration


def _ascii(b: bytes) -> str:
    return b.decode("ascii", errors="ignore").strip()


def _unit_to_uV(unit: str) -> float:
    u = unit.strip().lower().replace("µ", "u")
    return {"v": 1e6, "mv": 1e3, "uv": 1.0, "nv": 1e-3}.get(u, 1.0)


def read_header(path):
    """Read only the header (fast) -- used by --inspect."""
    with open(path, "rb") as f:
        fixed = f.read(256)
        if len(fixed) < 256:
            raise ValueError(f"{path}: file too short to be EDF")
        version = _ascii(fixed[0:8])
        if fixed[0:1] == b"\xff":
            raise ValueError(f"{path}: BDF (24-bit) files are not supported")
        ns = int(_ascii(fixed[252:256]))
        ext = f.read(256 * ns)
    return fixed, ext, ns, version


def read_edf(path, labels_only=False) -> EDFFile:
    path = str(path)
    fixed, ext, ns, _ = read_header(path)

    patient_id = _ascii(fixed[8:88])
    recording_id = _ascii(fixed[88:168])
    start_date = _ascii(fixed[168:176])
    start_time = _ascii(fixed[176:184])
    header_bytes = int(_ascii(fixed[184:192]))
    n_records = int(_ascii(fixed[236:244]) or -1)
    rec_dur = float(_ascii(fixed[244:252]) or 1.0)

    # column-wise signal header
    off = 0

    def field(width):
        nonlocal off
        out = [_ascii(ext[off + i * width: off + (i + 1) * width]) for i in range(ns)]
        off += ns * width
        return out

    labels = field(16)
    _transducer = field(80)
    units = field(8)
    pmin = np.array([float(x) for x in field(8)])
    pmax = np.array([float(x) for x in field(8)])
    dmin = np.array([float(x) for x in field(8)])
    dmax = np.array([float(x) for x in field(8)])
    _prefilt = field(80)
    nsamp = np.array([int(x) for x in field(8)])
    _reserved = field(32)

    if rec_dur <= 0:
        rec_dur = 1.0
    samples_per_record = int(nsamp.sum())

    if labels_only:
        sigs = [EDFSignal(l, float(n) / rec_dur, np.empty(0), u) for l, n, u in zip(labels, nsamp, units)]
        return EDFFile(path, n_records, rec_dur, start_date, start_time, patient_id, recording_id,
                       [s for s in sigs if "annotation" not in s.label.lower()])

    size = Path(path).stat().st_size
    if n_records < 0:   # "unknown" -> infer from file size
        n_records = (size - header_bytes) // (2 * samples_per_record)
    expected = header_bytes + 2 * samples_per_record * n_records
    if size < expected:   # truncated file -> keep complete records only
        n_records = (size - header_bytes) // (2 * samples_per_record)

    raw = np.fromfile(path, dtype="<i2", count=samples_per_record * n_records, offset=header_bytes)
    raw = raw.reshape(n_records, samples_per_record)

    signals, col = [], 0
    for i in range(ns):
        n_i = int(nsamp[i])
        block = raw[:, col: col + n_i]
        col += n_i
        if "annotation" in labels[i].lower():
            continue
        dig = block.reshape(-1).astype(np.float64)
        span_d = dmax[i] - dmin[i]
        gain = (pmax[i] - pmin[i]) / span_d if span_d != 0 else 1.0
        phys = (dig - dmin[i]) * gain + pmin[i]
        phys *= _unit_to_uV(units[i])
        signals.append(EDFSignal(labels[i], n_i / rec_dur, phys, "uV"))

    return EDFFile(path, n_records, rec_dur, start_date, start_time, patient_id, recording_id, signals)
