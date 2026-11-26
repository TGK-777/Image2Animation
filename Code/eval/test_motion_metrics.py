"""Tests on a synthetic in-place side-view walk (facing right, +x forward, y down)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import motion_metrics as mm  # noqa: E402

FACING = "right"


def _dir(a):
    """Unit vector at angle a (rad) from straight down, positive = forward (+x)."""
    return np.array([np.sin(a), np.cos(a)])


def walk(T: int, phase0: float = np.pi / 2) -> np.ndarray:
    """Phase = 2*pi*t/T + phase0. Loop closure is tested at phase0 = 0 and pi/2."""
    kp = np.zeros((T, mm.NUM_KP, 2))
    limbs = [
        (mm.L_SHO, mm.L_ELB, mm.L_WRI, mm.L_HIP, mm.L_KNEE, mm.L_ANK, mm.L_TOE, 0.0, -3.0),
        (mm.R_SHO, mm.R_ELB, mm.R_WRI, mm.R_HIP, mm.R_KNEE, mm.R_ANK, mm.R_TOE, np.pi, 3.0),
    ]
    for t in range(T):
        ph = 2 * np.pi * t / T + phase0
        sho = np.array([0.0, -50.0])
        kp[t, mm.NOSE] = sho + [4, -14]
        for i in (mm.L_EYE, mm.R_EYE, mm.L_EAR, mm.R_EAR):
            kp[t, i] = sho + [3, -12]
        for s, e, w, h, k, a, toe, off, sx in limbs:
            kp[t, s] = sho + [sx, 0]
            kp[t, h] = [sx, 0]
            th = np.radians(30) * np.sin(ph + off)
            kf = np.radians(30) * (1 + np.sin(ph + off + np.pi / 2))  # knee flexion 0..60 deg
            kp[t, k] = kp[t, h] + 25 * _dir(th)
            sa = th - kf
            kp[t, a] = kp[t, k] + 25 * _dir(sa)
            kp[t, toe] = kp[t, a] + 10 * _dir(sa + np.pi / 2)
            ua = -np.radians(25) * np.sin(ph + off)
            kp[t, e] = kp[t, s] + 20 * _dir(ua)
            kp[t, w] = kp[t, e] + 20 * _dir(ua - np.radians(25) * (1 + np.sin(ph + off)))
    return kp


@pytest.fixture(params=[8, 16])
def kp(request):
    return walk(request.param)


def test_ideal(kp):
    assert mm.bone_length_cv(kp)[0] < 1e-6
    assert mm.knee_elbow_violations(kp, FACING) == 0.0
    assert mm.loop_closure(kp) < 2.0
    assert mm.knee_elbow_violations(kp, "left") > 0.1  # facing matters


def test_noise_raises_jitter(kp):
    rng = np.random.default_rng(0)
    noisy = kp + rng.normal(0, 4.0, kp.shape)
    assert mm.jitter(noisy) > 1.5 * mm.jitter(kp)


def test_shin_scale_raises_bone_cv(kp):
    bad = kp.copy()
    half = np.arange(len(kp)) % 2 == 0
    bad[half, mm.L_ANK] = kp[half, mm.L_KNEE] + 1.3 * (kp[half, mm.L_ANK] - kp[half, mm.L_KNEE])
    assert mm.bone_length_cv(bad)[1]["shin_l"] > 0.05
    assert mm.bone_length_cv(bad)[0] > mm.bone_length_cv(kp)[0] + 0.005


def test_mirrored_knee_raises_violations(kp):
    bad = kp.copy()
    hip, ank = kp[:, mm.L_HIP], kp[:, mm.L_ANK]
    u = (ank - hip) / np.linalg.norm(ank - hip, axis=-1, keepdims=True)
    n = np.stack([u[:, 1], -u[:, 0]], -1)
    off = ((kp[:, mm.L_KNEE] - hip) * n).sum(-1, keepdims=True)
    bad[:, mm.L_KNEE] = kp[:, mm.L_KNEE] - 2 * off * n  # reflect across the hip-ankle line
    assert mm.knee_elbow_violations(bad, FACING) > 0.05


def test_stance_drag_raises_foot_slide(kp):
    bad = kp.copy()
    for foot in (mm.L_ANK, mm.R_ANK, mm.L_TOE, mm.R_TOE):
        p = kp[:, foot]
        idx = np.flatnonzero(p[:, 1] >= p[:, 1].max() - 0.05 * 100)
        bad[idx[::2], foot, 0] += 40.0  # uneven forward drag during stance
    assert mm.foot_slide(bad) > mm.foot_slide(kp) + 0.1


@pytest.mark.parametrize("T", [8, 16])
@pytest.mark.parametrize("phase0", [0.0, np.pi / 2])
def test_loop_closure_any_start(T, phase0):
    """A smooth cycle stays near 1 wherever it starts; dropped frames break the seam."""
    kp = walk(T, phase0)
    assert mm.loop_closure(kp) < 2.0
    assert mm.loop_closure(kp[:-3]) > 1.5 * mm.loop_closure(kp)


def test_hidden_points_are_ignored(kp):
    bad, vis = kp.copy(), np.ones(kp.shape[:2])
    bad[1, mm.L_WRI] = [999.0, -999.0]
    vis[1, mm.L_WRI] = 0
    assert mm.jitter(bad) > 3 * mm.jitter(kp)
    assert mm.jitter(bad, vis) < 1.5 * mm.jitter(kp)
    assert abs(mm.loop_closure(bad, vis) - mm.loop_closure(kp)) < 0.5


def test_pck(kp):
    assert mm.pck(kp, kp) == 1.0
    ext = kp.max(1) - kp.min(1)
    diag = np.hypot(ext[:, 0], ext[:, 1])
    shifted = kp + np.stack([0.2 * diag, np.zeros(len(kp))], -1)[:, None, :]
    assert mm.pck(shifted, kp) == 0.0


def test_summarize(kp):
    s = mm.summarize(kp, FACING)
    assert set(s) == {"bone_cv", "violations", "foot_slide", "loop_closure", "jitter"}
