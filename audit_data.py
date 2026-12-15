"""Audit the real DeepSense 6G V2V scenario CSVs (36-39).

Establishes, from the data alone, every dataset fact the manuscript will state:
frame counts, sequence structure, label algebra, power-column sanity, GPS validity.
Nothing here is assumed -- each claim is checked and printed with its evidence.
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

SCENARIOS = [36, 37, 38, 39]
B_A = 64          # beams per array
A = 4             # phased arrays
B = A * B_A       # 256 overall codebook


def load(root: pathlib.Path, s: int) -> pd.DataFrame:
    return pd.read_csv(root / f"scenario{s}.csv", low_memory=False)


def audit_scenario(df: pd.DataFrame, s: int) -> dict:
    out = {"scenario": s, "rows": int(len(df))}

    # --- sequence structure -------------------------------------------------
    out["n_sequences"] = int(df["seq_index"].nunique())
    seq_sizes = df.groupby("seq_index").size()
    out["seq_len_min"] = int(seq_sizes.min())
    out["seq_len_max"] = int(seq_sizes.max())
    out["seq_len_median"] = float(seq_sizes.median())

    # --- label algebra: overall-beam == (a*-1)*64 + i* ----------------------
    ob = df["unit1_overall-beam"].to_numpy()
    out["overall_beam_min"] = int(np.nanmin(ob))
    out["overall_beam_max"] = int(np.nanmax(ob))

    pwr_cols = [f"unit1_pwr{a}_max-pwr" for a in range(1, A + 1)]
    bb_cols = [f"unit1_pwr{a}_best-beam" for a in range(1, A + 1)]
    P = df[pwr_cols].to_numpy(float)          # measured max power per array
    BB = df[bb_cols].to_numpy(float)          # best in-array beam per array

    a_star = np.nanargmax(P, axis=1)          # array with the strongest beam
    i_star = BB[np.arange(len(df)), a_star]   # its in-array beam index
    reconstructed = a_star * B_A + i_star

    valid = ~np.isnan(ob) & ~np.isnan(reconstructed)
    out["label_algebra_match"] = float(np.mean(reconstructed[valid] == ob[valid]))
    out["label_algebra_n"] = int(valid.sum())

    # in-array index range actually observed
    out["in_array_beam_min"] = float(np.nanmin(BB))
    out["in_array_beam_max"] = float(np.nanmax(BB))

    # --- array usage distribution ------------------------------------------
    arr_from_ob = (ob[valid] // B_A).astype(int)
    counts = np.bincount(arr_from_ob, minlength=A)
    out["array_usage_frac"] = (counts / counts.sum()).round(4).tolist()

    # --- measured power sanity ---------------------------------------------
    Pv = P[valid]
    best = np.nanmax(Pv, axis=1)
    second = np.sort(Pv, axis=1)[:, -2]
    with np.errstate(divide="ignore", invalid="ignore"):
        face_margin_db = 10 * np.log10(best / second)
    face_margin_db = face_margin_db[np.isfinite(face_margin_db)]
    out["face_margin_db_median"] = float(np.median(face_margin_db))
    out["face_margin_db_p10"] = float(np.percentile(face_margin_db, 10))
    out["face_margin_db_p90"] = float(np.percentile(face_margin_db, 90))

    minp = df[[f"unit1_pwr{a}_min-pwr" for a in range(1, A + 1)]].to_numpy(float)
    out["min_pwr_global_min"] = float(np.nanmin(minp))
    out["max_pwr_global_max"] = float(np.nanmax(P))
    # dynamic range within the best array (max vs min over its 64 beams)
    with np.errstate(divide="ignore", invalid="ignore"):
        dr = 10 * np.log10(P[valid][np.arange(valid.sum()), a_star[valid]]
                           / minp[valid][np.arange(valid.sum()), a_star[valid]])
    dr = dr[np.isfinite(dr)]
    out["best_array_dynrange_db_median"] = float(np.median(dr))

    # --- GPS validity -------------------------------------------------------
    for u in (1, 2):
        lat = df[f"unit{u}_gps1_lat"].to_numpy(float)
        lon = df[f"unit{u}_gps1_lon"].to_numpy(float)
        out[f"unit{u}_gps_nan_frac"] = float(np.mean(np.isnan(lat) | np.isnan(lon)))
        out[f"unit{u}_lat_range"] = [float(np.nanmin(lat)), float(np.nanmax(lat))]
        out[f"unit{u}_lon_range"] = [float(np.nanmin(lon)), float(np.nanmax(lon))]

    # inter-vehicle range (equirectangular, adequate at these separations)
    lat1 = np.radians(df["unit1_gps1_lat"].to_numpy(float))
    lon1 = np.radians(df["unit1_gps1_lon"].to_numpy(float))
    lat2 = np.radians(df["unit2_gps1_lat"].to_numpy(float))
    lon2 = np.radians(df["unit2_gps1_lon"].to_numpy(float))
    Rm = 6371000.0
    x = (lon2 - lon1) * np.cos(0.5 * (lat1 + lat2)) * Rm
    y = (lat2 - lat1) * Rm
    rng = np.hypot(x, y)
    out["range_m_median"] = float(np.nanmedian(rng))
    out["range_m_p05"] = float(np.nanpercentile(rng, 5))
    out["range_m_p95"] = float(np.nanpercentile(rng, 95))

    # --- temporal cadence ---------------------------------------------------
    t = pd.to_datetime(df["timestamp"], format="%H-%M-%S.%f", errors="coerce")
    dt = t.diff().dt.total_seconds().to_numpy()
    dt = dt[np.isfinite(dt) & (dt > 0) & (dt < 5)]
    out["sample_dt_median_s"] = float(np.median(dt)) if dt.size else None

    # --- beam volatility (how often the label moves between samples) --------
    same_seq = df["seq_index"].to_numpy()
    move = (np.diff(ob) != 0) & (np.diff(same_seq) == 0)
    out["beam_change_rate"] = float(np.mean(move))
    jump = np.abs(np.diff(ob))[np.diff(same_seq) == 0]
    out["beam_jump_median"] = float(np.median(jump))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results/audit.json")
    args = ap.parse_args()

    root = pathlib.Path(args.data_root)
    rows = []
    for s in SCENARIOS:
        df = load(root, s)
        r = audit_scenario(df, s)
        rows.append(r)
        print(f"\n=== scenario {s} " + "=" * 50)
        for k, v in r.items():
            print(f"  {k:32s} {v}")

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {outp}")

    tot = sum(r["rows"] for r in rows)
    print(f"\nTOTAL rows across S36-S39: {tot}")


if __name__ == "__main__":
    main()
