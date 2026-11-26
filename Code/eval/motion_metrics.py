"""Pose-based motion metrics for looping side-view walk cycles (numpy only).

kp: float (T, K, 2) pixels, image y grows downward. vis: optional (T, K) 0/1.
The cycle loops: frame T-1 is followed by frame 0. Layout: Project Notes/05_Label_Rules.md.
"""
from __future__ import annotations

import numpy as np

# 19-keypoint layout (05_Label_Rules.md: COCO-17 + toe tips at 17/18; left/right = character's own).
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
L_TOE, R_TOE = 17, 18
NUM_KP = 19

BONES: dict[str, tuple[int, int]] = {
    "upper_arm_l": (L_SHO, L_ELB), "upper_arm_r": (R_SHO, R_ELB),
    "forearm_l": (L_ELB, L_WRI), "forearm_r": (R_ELB, R_WRI),
    "thigh_l": (L_HIP, L_KNEE), "thigh_r": (R_HIP, R_KNEE),
    "shin_l": (L_KNEE, L_ANK), "shin_r": (R_KNEE, R_ANK),
    "foot_l": (L_ANK, L_TOE), "foot_r": (R_ANK, R_TOE),
}  # No shoulder/hip width: in a side view both points nearly coincide, so their CV is detector noise.
# (hip, knee, ankle) per leg and (shoulder, elbow, wrist) per arm.
LEGS = ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK))
ARMS = ((L_SHO, L_ELB, L_WRI), (R_SHO, R_ELB, R_WRI))


def _vis(kp: np.ndarray, vis: np.ndarray | None) -> np.ndarray:
    """Boolean (T, K) visibility; all True when vis is None."""
    if vis is None:
        return np.ones(kp.shape[:2], dtype=bool)
    return np.asarray(vis) > 0


def _body_height(kp: np.ndarray, vis: np.ndarray | None = None) -> float:
    """median_t (max_k y - min_k y) over visible keypoints."""
    v = _vis(kp, vis)
    y = kp[..., 1]
    hi = np.where(v, y, -np.inf).max(axis=1)
    lo = np.where(v, y, np.inf).min(axis=1)
    ok = np.isfinite(hi) & np.isfinite(lo)
    return float(np.median(hi[ok] - lo[ok])) if ok.any() else 0.0


def pck(pred: np.ndarray, gt: np.ndarray, vis: np.ndarray | None = None, thr: float = 0.1) -> float:
    """PCK = #{visible gt kp with ||pred-gt|| <= thr * diag_t} / #{visible gt kp}.

    diag_t = diagonal of the bounding box of the visible GT keypoints of frame t.
    """
    v = _vis(gt, vis)
    big = np.where(v[..., None], gt, np.nan)
    with np.errstate(all="ignore"):
        ext = np.nanmax(big, axis=1) - np.nanmin(big, axis=1)  # (T, 2); all-hidden frames give nan
    diag = np.hypot(ext[:, 0], ext[:, 1])
    dist = np.linalg.norm(pred - gt, axis=-1)
    hit = (dist <= thr * diag[:, None]) & v
    return float(hit.sum() / v.sum()) if v.any() else float("nan")


def bone_length_cv(kp: np.ndarray, vis: np.ndarray | None = None) -> tuple[float, dict[str, float]]:
    """Per bone: CV = std_t(L_t) / mean_t(L_t), L_t = ||p_a - p_b|| over frames where both ends are
    visible (needs >= 2 frames). Returns (mean over bones, {bone: CV})."""
    v = _vis(kp, vis)
    out: dict[str, float] = {}
    for name, (a, b) in BONES.items():
        ok = v[:, a] & v[:, b]
        if ok.sum() < 2:
            continue
        length = np.linalg.norm(kp[ok, a] - kp[ok, b], axis=-1)
        m = length.mean()
        out[name] = float(length.std() / m) if m > 0 else 0.0
    return (float(np.mean(list(out.values()))) if out else float("nan")), out


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle (deg) at b between b->a and b->c: arccos(u.w / |u||w|)."""
    u, w = a - b, c - b
    cos = (u * w).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def knee_elbow_violations(kp: np.ndarray, facing: str, vis: np.ndarray | None = None,
                          tol: float = 0.03, min_angle: float = 30.0) -> float:
    """Fraction of (frame, joint) pairs (2 knees + 2 elbows per frame) that violate a rule.

    Wrong-way knee: with u = (ankle-hip)/|ankle-hip|, n = (u_y, -u_x) (the +x side for a leg that
    points down), d = +1 facing right / -1 facing left, offset = d * (knee-hip).n; violation when
    offset < -tol * |ankle-hip| (knee behind the hip-ankle line). Collapsed: interior angle
    (knee or elbow) < min_angle degrees. Pairs with a hidden point are skipped.
    """
    if facing not in ("left", "right"):
        raise ValueError("facing must be 'left' or 'right'")
    d = 1.0 if facing == "right" else -1.0
    v = _vis(kp, vis)
    bad = total = 0
    for h, k, a in LEGS:
        ok = v[:, h] & v[:, k] & v[:, a]
        line = kp[:, a] - kp[:, h]
        ln = np.maximum(np.linalg.norm(line, axis=-1), 1e-12)
        n = np.stack([line[:, 1], -line[:, 0]], -1) / ln[:, None]
        off = d * ((kp[:, k] - kp[:, h]) * n).sum(-1)
        wrong = off < -tol * ln
        collapsed = _angle(kp[:, h], kp[:, k], kp[:, a]) < min_angle
        bad += int(((wrong | collapsed) & ok).sum())
        total += int(ok.sum())
    for s, e, w in ARMS:
        ok = v[:, s] & v[:, e] & v[:, w]
        bad += int(((_angle(kp[:, s], kp[:, e], kp[:, w]) < min_angle) & ok).sum())
        total += int(ok.sum())
    return bad / total if total else float("nan")


def foot_slide(kp: np.ndarray, vis: np.ndarray | None = None, stance_frac: float = 0.05) -> float:
    """Horizontal speed inconsistency of the feet while planted, in leg lengths per frame.

    Per foot: point p_t = toe if visible else ankle (per frame). Stance = frames with
    y_t >= max_t y - stance_frac * H (H = body height; y grows downward). Speed v_t = x_{t+1}-x_t
    (cyclic; a stance frame needs the next frame visible). Result = mean over feet of
    mean_{t in stance} |v_t - median_stance v|, divided by the
    mean hip->ankle distance of both legs. 0 for a perfectly constant stance speed.
    """
    v = _vis(kp, vis)
    height = _body_height(kp, vis)
    legs = [np.linalg.norm(kp[:, a] - kp[:, h], axis=-1)[v[:, h] & v[:, a]] for h, _, a in LEGS]
    leg = float(np.mean(np.concatenate(legs))) if any(len(x) for x in legs) else 0.0
    if leg <= 0 or height <= 0:
        return float("nan")
    vals = []
    for ank, toe in ((L_ANK, L_TOE), (R_ANK, R_TOE)):
        use_toe = v[:, toe]
        ok = use_toe | v[:, ank]
        p = np.where(use_toe[:, None], kp[:, toe], kp[:, ank])
        if not ok.any():
            continue
        stance = ok & np.roll(ok, -1) & (p[:, 1] >= p[ok, 1].max() - stance_frac * height)
        speed = np.roll(p[:, 0], -1) - p[:, 0]
        sv = speed[stance]
        if sv.size:
            vals.append(np.abs(sv - np.median(sv)).mean())
    return float(np.mean(vals) / leg) if vals else float("nan")


def _acc_pairs(kp: np.ndarray, vis: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(T, K) ||kp[t+1] - 2 kp[t] + kp[t-1]|| (indices mod T), and the mask of k visible at t-1, t, t+1."""
    v = _vis(kp, vis)
    ok = v & np.roll(v, -1, axis=0) & np.roll(v, 1, axis=0)
    d = np.linalg.norm(np.roll(kp, -1, axis=0) - 2 * kp + np.roll(kp, 1, axis=0), axis=-1)
    return d, ok


def loop_closure(kp: np.ndarray, vis: np.ndarray | None = None) -> float:
    """Seam acceleration over in-sequence acceleration: mean(a_{T-1}, a_0) / median(a_1 .. a_{T-2}).

    a_t = mean over visible joints of the second difference at t (indices mod T); only a_{T-1} and
    a_0 use the wrap. A smooth loop stays near 1 wherever it starts; a position jump or a velocity
    reversal at the seam gives well above 1. Needs T >= 3.
    """
    d, ok = _acc_pairs(kp, vis)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(ok, d, 0.0).sum(1) / ok.sum(1)
    if len(a) < 3:
        return float("nan")
    ref = np.nanmedian(a[1:-1])
    return float(np.nanmean(a[[-1, 0]]) / ref) if ref > 0 else float("nan")


def jitter(kp: np.ndarray, vis: np.ndarray | None = None) -> float:
    """mean over (t, k) with k visible at t-1, t, t+1 of ||kp[t+1] - 2 kp[t] + kp[t-1]|| (mod T) / H."""
    d, ok = _acc_pairs(kp, vis)
    h = _body_height(kp, vis)
    return float(d[ok].mean() / h) if h > 0 and ok.any() else float("nan")


def summarize(kp: np.ndarray, facing: str, vis: np.ndarray | None = None) -> dict[str, float]:
    """Scalar metrics: bone_cv, violations, foot_slide, loop_closure, jitter."""
    return {
        "bone_cv": bone_length_cv(kp, vis)[0],
        "violations": knee_elbow_violations(kp, facing, vis),
        "foot_slide": foot_slide(kp, vis),
        "loop_closure": loop_closure(kp, vis),
        "jitter": jitter(kp, vis),
    }
