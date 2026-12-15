"""Data loading, causal feature construction, and leakage-free splits.

Task (DeepSense 6G V2V, scenarios 36-39): from a causal window of T_x samples
ending at t, predict the overall beam index at t+1, together with its
factorisation into the active array face a and the in-array beam i.

Every feature is built from information available at or before time t.
Labels come from t+1. Splits are disjoint at the sequence level.
"""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd

B_A = 64          # beams per array face
A = 4             # phased array faces
B = A * B_A       # 256 overall codebook
EARTH_R = 6371000.0
SCENARIOS = (36, 37, 38, 39)


# --------------------------------------------------------------------------
# raw load
# --------------------------------------------------------------------------
def load_scenario(root: pathlib.Path, s: int) -> pd.DataFrame:
    df = pd.read_csv(pathlib.Path(root) / f"scenario{s}.csv", low_memory=False)
    df = df.sort_values(["seq_index", "abs_index"]).reset_index(drop=True)
    df["scenario"] = s
    return df


def _enu(lat1, lon1, lat2, lon2):
    """Local east/north offset of unit2 relative to unit1, in metres."""
    la1, lo1 = np.radians(lat1), np.radians(lon1)
    la2, lo2 = np.radians(lat2), np.radians(lon2)
    east = (lo2 - lo1) * np.cos(0.5 * (la1 + la2)) * EARTH_R
    north = (la2 - la1) * EARTH_R
    return east, north


def _unwrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def base_signals(df: pd.DataFrame) -> dict:
    """Per-sample quantities derived from the real columns (no windowing yet)."""
    seq = df["seq_index"].to_numpy()

    lat1 = df["unit1_gps1_lat"].to_numpy(float)
    lon1 = df["unit1_gps1_lon"].to_numpy(float)
    lat2 = df["unit2_gps1_lat"].to_numpy(float)
    lon2 = df["unit2_gps1_lon"].to_numpy(float)

    east, north = _enu(lat1, lon1, lat2, lon2)
    rng = np.hypot(east, north)

    # receiver heading from its own GPS track, within a sequence
    de = np.zeros_like(east)
    dn = np.zeros_like(north)
    e1 = (lon1 - np.roll(lon1, 1)) * np.cos(np.radians(lat1)) * EARTH_R * np.pi / 180
    n1 = (lat1 - np.roll(lat1, 1)) * EARTH_R * np.pi / 180
    same = np.r_[False, seq[1:] == seq[:-1]]
    de[same] = e1[same]
    dn[same] = n1[same]
    # Smooth the heading estimate over ~1 s (10 samples at 10 Hz) using a
    # TRAILING window.  A centred window ('same') would let the estimate at t
    # depend on displacement after t, leaking future trajectory into a feature
    # used to predict a future beam; mode='full' truncated to n is causal.
    k = 10
    ker = np.ones(k) / k
    de_s = np.convolve(de, ker, mode="full")[:len(de)]
    dn_s = np.convolve(dn, ker, mode="full")[:len(dn)]
    heading = np.degrees(np.arctan2(de_s, dn_s))          # 0 = north
    speed1 = np.hypot(de_s, dn_s) * 10.0                  # m/s at 10 Hz

    bearing_abs = np.degrees(np.arctan2(east, north))
    bearing_rel = _unwrap_deg(bearing_abs - heading)       # transmitter angle in rx frame

    ob = df["unit1_overall-beam"].to_numpy(float)
    arr = np.floor(ob / B_A).astype(int)
    inb = (ob - arr * B_A).astype(int)

    P = df[[f"unit1_pwr{a}_max-pwr" for a in range(1, A + 1)]].to_numpy(float)
    Pmin = df[[f"unit1_pwr{a}_min-pwr" for a in range(1, A + 1)]].to_numpy(float)
    BBc = df[[f"unit1_pwr{a}_best-beam" for a in range(1, A + 1)]].to_numpy(float)

    return dict(seq=seq, east=east, north=north, rng=rng, heading=heading,
                speed1=speed1, bearing_rel=bearing_rel, ob=ob, arr=arr, inb=inb,
                P=P, Pmin=Pmin, BB=BBc, scenario=df["scenario"].to_numpy())


# --------------------------------------------------------------------------
# windowed, causal feature matrix
# --------------------------------------------------------------------------
def build_windows(sig: dict, t_x: int = 5, horizon: int = 1):
    """Return X (features from t-t_x+1..t), labels at t+H, and sequence ids.

    ``horizon`` is the prediction lead in samples (the data is logged at 10 Hz,
    so H=10 is one second ahead).  A window is emitted only when all of
    t-t_x+1 .. t+H share one seq_index, so no window straddles a sequence
    boundary and no label is drawn from a different drive.
    """
    seq = sig["seq"]
    n = len(seq)
    H = horizon
    idx = np.arange(t_x - 1, n - H)                 # t index; label at t+H
    lo = idx - t_x + 1
    ok = (seq[lo] == seq[idx]) & (seq[idx + H] == seq[idx])
    idx = idx[ok]

    feats, names = [], []

    def add(v, nm):
        feats.append(np.asarray(v, float).reshape(len(idx), -1))
        w = feats[-1].shape[1]
        names.extend([nm] if w == 1 else [f"{nm}_{j}" for j in range(w)])

    # --- geometry at t and its recent history ------------------------------
    for lag in range(t_x):
        j = idx - lag
        add(sig["rng"][j], f"range_lag{lag}")
        add(np.sin(np.radians(sig["bearing_rel"][j])), f"bear_sin_lag{lag}")
        add(np.cos(np.radians(sig["bearing_rel"][j])), f"bear_cos_lag{lag}")

    # --- geometric rates ----------------------------------------------------
    add(sig["rng"][idx] - sig["rng"][idx - t_x + 1], "range_rate")
    add(_unwrap_deg(sig["bearing_rel"][idx] - sig["bearing_rel"][idx - t_x + 1]),
        "bearing_rate")
    add(sig["speed1"][idx], "speed_rx")
    add(sig["east"][idx], "east")
    add(sig["north"][idx], "north")

    # --- beam feedback history (causal: decisions already made) ------------
    for lag in range(t_x):
        j = idx - lag
        add(sig["inb"][j] / B_A, f"inbeam_lag{lag}")
        add(np.sin(2 * np.pi * sig["inb"][j] / B_A), f"inbeam_sin_lag{lag}")
        add(np.cos(2 * np.pi * sig["inb"][j] / B_A), f"inbeam_cos_lag{lag}")
        for a in range(A):
            add((sig["arr"][j] == a).astype(float), f"arr{a}_lag{lag}")

    # beam drift over the window
    add(sig["inb"][idx] - sig["inb"][idx - t_x + 1], "inbeam_drift")
    add(sig["ob"][idx] - sig["ob"][idx - t_x + 1], "beam_drift")

    # --- measured power at t (log domain) ----------------------------------
    Pt = np.maximum(sig["P"][idx], 1e-12)
    add(np.log10(Pt), "logP")
    srt = np.sort(Pt, axis=1)
    add(np.log10(srt[:, -1] / srt[:, -2]), "face_margin_log")
    add(np.log10(np.maximum(sig["Pmin"][idx], 1e-12)), "logPmin")

    X = np.hstack(feats)
    y_b = sig["ob"][idx + H].astype(int)
    y_a = sig["arr"][idx + H].astype(int)
    y_i = sig["inb"][idx + H].astype(int)

    meta = dict(
        t_index=idx,                         # row index of the window's last sample
        seq=seq[idx],
        scenario=sig["scenario"][idx],
        rng=sig["rng"][idx + H],
        bearing=sig["bearing_rel"][idx + H],
        bearing_t=sig["bearing_rel"][idx],   # causal: angle known at t
        speed=sig["speed1"][idx + H],
        P_next=sig["P"][idx + H],            # measured power per face at t+H
        Pmin_next=sig["Pmin"][idx + H],
        BB_next=sig["BB"][idx + H],          # best in-array index of each face
        b_prev=sig["ob"][idx].astype(int),   # persistence prediction
        a_prev=sig["arr"][idx].astype(int),
        i_prev=sig["inb"][idx].astype(int),
    )
    return X, y_b, y_a, y_i, meta, names


def assemble(root, scenarios=SCENARIOS, t_x=5, horizon=1):
    """Build windows for each scenario; returns a dict keyed by scenario."""
    out = {}
    for s in scenarios:
        df = load_scenario(root, s)
        sig = base_signals(df)
        X, y_b, y_a, y_i, meta, names = build_windows(sig, t_x=t_x,
                                                      horizon=horizon)
        out[s] = dict(X=X, y_b=y_b, y_a=y_a, y_i=y_i, meta=meta, names=names)
    return out


def seq_split(seq_ids, seed=0, fracs=(0.7, 0.1, 0.2)):
    """Disjoint train/val/test masks assigned at whole-sequence granularity."""
    uniq = np.unique(seq_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n = len(perm)
    n_tr = int(round(fracs[0] * n))
    n_va = int(round(fracs[1] * n))
    tr, va = set(perm[:n_tr]), set(perm[n_tr:n_tr + n_va])
    m_tr = np.array([q in tr for q in seq_ids])
    m_va = np.array([q in va for q in seq_ids])
    m_te = ~(m_tr | m_va)
    return m_tr, m_va, m_te


def random_split(n, seed=0, fracs=(0.7, 0.1, 0.2)):
    """Sample-level split -- used ONLY to quantify the leakage it causes."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(round(fracs[0] * n))
    n_va = int(round(fracs[1] * n))
    m_tr = np.zeros(n, bool); m_tr[perm[:n_tr]] = True
    m_va = np.zeros(n, bool); m_va[perm[n_tr:n_tr + n_va]] = True
    m_te = ~(m_tr | m_va)
    return m_tr, m_va, m_te
