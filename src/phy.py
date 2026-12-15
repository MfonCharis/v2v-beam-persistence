"""Physical-layer metrics computed from the receiver's measured beam powers.

The DeepSense V2V CSVs report, per sample and per array face a, the received
power of that face's strongest beam (``max-pwr``) and of its weakest beam
(``min-pwr``), together with the winning in-array index.  The full 64-entry
power vector is not part of the index files.  That is enough to define the
communication SNR exactly and to bracket the achievable rate rigorously, which
is what this module does -- no quantity here is assumed.

Definitions
-----------
Received power of beam b = (a, i) at sample t is P_t(b).  The measured
signal-to-noise ratio is

    SNR_t(b) = P_t(b) / sigma^2,

with sigma^2 the noise floor estimated per scenario (see ``noise_floor``).
The receiver-reported powers are on a linear, uncalibrated scale, so SNR is
referenced to that estimated floor rather than to an absolute noise power; all
SNR figures are therefore relative and are reported as such.

For a probed candidate set S the receiver measures every beam in S and keeps
the strongest, so the delivered rate is log2(1 + max_{b in S} SNR_t(b)).
Because only the per-face max and min are known, ``rate_retention_bounds``
returns the exact lower and upper envelope of that quantity.
"""
from __future__ import annotations

import numpy as np

B_A, A = 64, 4


def noise_floor(P_max: np.ndarray, P_min: np.ndarray, q: float = 1.0) -> float:
    """Estimate sigma^2 from the weakest beam of the three non-active faces.

    A face that is not carrying the link contributes essentially noise plus
    sidelobe leakage; its weakest beam is the most noise-like quantity the
    index files expose.  The q-th percentile of those values is taken as the
    floor.
    """
    a_star = np.nanargmax(P_max, axis=1)
    off = np.ones_like(P_max, dtype=bool)
    off[np.arange(len(P_max)), a_star] = False
    vals = P_min[off]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    return float(np.percentile(vals, q))


def snr_db(P: np.ndarray, sigma2: float) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(P, 1e-15) / sigma2)


def _rate(snr_lin):
    return np.log2(1.0 + np.maximum(snr_lin, 0.0))


def _probed_power_bounds(topk_beams, y_b, P_next, Pmin_next, BB_next=None):
    """Tightest bounds on the strongest probed power given the reported data.

    For each face a the dataset reports P^max(a), P^min(a) and the in-array index
    of the strongest beam. A probed beam that IS its face's strongest beam has
    known power P^max(a). Any other beam's power can be anything in
    [P^min(a), P^max(a)] (it may be the face's weakest beam, or arbitrarily close
    to the strongest), so its contribution to the lower bound is P^min(a) and to
    the upper bound P^max(a). The strongest probed power therefore lies in
    [max over probed beams of their lower values,
     max over probed beams of their upper values],
    and both ends are attained or approached by some power vector consistent
    with the report (Appendix A). If the overall best beam is probed, both ends
    equal the optimum.
    """
    n = len(y_b)
    rows = np.arange(n)[:, None]
    faces = (topk_beams // B_A).astype(int)
    inarr = (topk_beams % B_A).astype(int)
    hit = (topk_beams == y_b[:, None]).any(axis=1)
    upper = P_next[rows, faces]
    lower = Pmin_next[rows, faces]
    if BB_next is not None:
        known = inarr == np.asarray(BB_next)[rows, faces].astype(int)
        lower = np.where(known, upper, lower)
    p_best = P_next[np.arange(n), (y_b // B_A).astype(int)]
    p_up = np.where(hit, p_best, upper.max(axis=1))
    p_lo = np.where(hit, p_best, lower.max(axis=1))
    return p_lo, p_up, p_best


def rate_retention_bounds(topk_beams: np.ndarray, y_b: np.ndarray,
                          P_next: np.ndarray, Pmin_next: np.ndarray,
                          sigma2: float, BB_next=None):
    """Tightest lower and upper bounds on normalised achievable rate.

    ``topk_beams`` is (N, K) of overall beam indices the receiver would probe.
    The bounds follow from ``_probed_power_bounds``; rate is monotone in power,
    so the power bounds map directly to rate bounds.
    """
    p_lo, p_up, p_best = _probed_power_bounds(topk_beams, y_b, P_next,
                                              Pmin_next, BB_next)
    r_best = _rate(p_best / sigma2)
    good = r_best > 0
    r_lo, r_up = _rate(p_lo / sigma2), _rate(p_up / sigma2)
    return (float(np.mean((r_lo[good] / r_best[good]).clip(0, 1))),
            float(np.mean((r_up[good] / r_best[good]).clip(0, 1))))


def face_penalty_db(pred_face: np.ndarray, y_a: np.ndarray,
                    P_next: np.ndarray) -> np.ndarray:
    """Exact measured power lost by committing to the wrong array face.

    Both terms are measured: the strongest beam of the chosen face and the
    strongest beam of the true face.  No interpolation is involved, so this is
    an exact per-sample link-budget penalty (0 dB when the face is correct).
    """
    n = len(y_a)
    p_sel = P_next[np.arange(n), pred_face]
    p_opt = P_next[np.arange(n), y_a]
    return 10.0 * np.log10(np.maximum(p_sel, 1e-15) / np.maximum(p_opt, 1e-15))


def outage_rate(topk_beams: np.ndarray, y_b: np.ndarray, P_next: np.ndarray,
                Pmin_next: np.ndarray, sigma2: float, thresh_db: float,
                BB_next=None):
    """Fraction of samples whose delivered SNR falls below a threshold.

    Returned as (optimistic, pessimistic), using the same power bounds as the
    rate.
    """
    p_lo, p_up, _ = _probed_power_bounds(topk_beams, y_b, P_next, Pmin_next,
                                         BB_next)
    return (float(np.mean(snr_db(p_up, sigma2) < thresh_db)),
            float(np.mean(snr_db(p_lo, sigma2) < thresh_db)))


def overhead_reduction(k: int, b_total: int = 256) -> float:
    """Fraction of the exhaustive sweep avoided when probing k beams."""
    return 1.0 - k / b_total


def hierarchical_overhead(k_in: int, b_a: int = B_A, a: int = A) -> float:
    """Overhead of face-then-beam search relative to a flat 256-beam sweep.

    The receiver confirms the predicted face using one probe per face, then
    refines with k_in probes inside it.
    """
    return (a + k_in) / (a * b_a)
