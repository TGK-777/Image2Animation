"""Walk cycle seen from the front: the pose a front-facing drawing can reach by 2D deformation.

A side-view walk needs the far side of the body, which a single front drawing does not contain.
"""
from __future__ import annotations

import numpy as np

from rig import (BONE_NAMES, L_ANK, L_ELB, L_HIP, L_KNEE, L_SHO, L_TOE, L_WRI, NOSE,
                 R_ANK, R_ELB, R_HIP, R_KNEE, R_SHO, R_TOE, R_WRI)


def front_walk(kp: np.ndarray, height: float, frames: int = 24):
    """Return (poses (T, 19, 2), depth (T, bones)). Depth decides what is drawn on top."""
    H = height
    poses = np.repeat(kp[None], frames, axis=0).astype(float)
    depth = np.zeros((frames, len(BONE_NAMES)))
    base = {"torso": 0.0, "head": 0.4, "uarm_l": 0.2, "farm_l": 0.3, "uarm_r": 0.2, "farm_r": 0.3,
            "thigh_l": -0.3, "shin_l": -0.3, "thigh_r": -0.3, "shin_r": -0.3}
    mid_x = (kp[L_HIP, 0] + kp[R_HIP, 0]) / 2
    for t in range(frames):
        phi = 2 * np.pi * t / frames
        s = np.sin(phi)
        lift = {"l": max(0.0, s) ** 2, "r": max(0.0, -s) ** 2}  # squared: feet leave and land softly
        P = poses[t]
        bob = -0.014 * H * s * s          # body is highest while one leg passes the other
        sway = -0.010 * H * s * np.sign(kp[L_HIP, 0] - mid_x)  # weight moves over the standing leg

        upper = [NOSE, 1, 2, 3, 4, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP]
        P[upper] += (sway, bob)
        P[L_SHO, 1] += 0.006 * H * s
        P[R_SHO, 1] -= 0.006 * H * s
        P[L_HIP, 1] -= 0.006 * H * s
        P[R_HIP, 1] += 0.006 * H * s

        for side, hip, knee, ank, toe in (("l", L_HIP, L_KNEE, L_ANK, L_TOE), ("r", R_HIP, R_KNEE, R_ANK, R_TOE)):
            up = lift[side]
            out = np.sign(kp[knee, 0] - mid_x)
            P[knee] += (sway * 0.5 + out * 0.006 * H * up, bob * 0.5 - 0.040 * H * up)
            P[ank] += (0.0, -0.070 * H * up)
            P[toe] += (0.0, -0.062 * H * up)

        # Arms swing opposite to the legs. Forward swing reads as the hand rising and moving inward.
        for side, other, sho, elb, wri in (("l", "r", L_SHO, L_ELB, L_WRI), ("r", "l", R_SHO, R_ELB, R_WRI)):
            fwd = lift[other] - 0.4 * lift[side]
            inward = -np.sign(kp[wri, 0] - mid_x)
            P[elb] += (inward * 0.004 * H * fwd, -0.016 * H * fwd)
            P[wri] += (inward * 0.012 * H * fwd, -0.042 * H * fwd)

        for b, name in enumerate(BONE_NAMES):
            z = base[name]
            if name.startswith(("thigh", "shin")):
                z += 0.2 * lift[name[-1]]
            if name.startswith(("uarm", "farm")):
                z += 0.4 * lift["r" if name[-1] == "l" else "l"]
            depth[t, b] = z
    return poses, depth
