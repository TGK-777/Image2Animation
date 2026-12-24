"""Read motion-capture BVH files and turn them into one common form.

Every clip, whatever its skeleton, becomes joint positions of the same 20 joints in a frame that walks along with
the person: axis 0 = forward, axis 1 = up, axis 2 = the person's left. Lengths are divided by the leg length, so
clips from different people can be compared.
"""
from __future__ import annotations

import pathlib
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d

JOINTS = ("pelvis", "neck", "head", "top", "l_sho", "l_elb", "l_wri", "l_hand", "r_sho", "r_elb", "r_wri", "r_hand",
          "l_hip", "l_knee", "l_ank", "l_toe", "r_hip", "r_knee", "r_ank", "r_toe")
J = {n: i for i, n in enumerate(JOINTS)}

# Joint names in the two collections. "+" adds the End Site below that joint.
CMU = {"pelvis": "Hips", "neck": "Neck1", "head": "Head", "top": "Head+", "l_sho": "LeftArm", "l_elb": "LeftForeArm",
       "l_wri": "LeftHand", "l_hand": "LeftHandIndex1", "r_sho": "RightArm", "r_elb": "RightForeArm",
       "r_wri": "RightHand", "r_hand": "RightHandIndex1", "l_hip": "LeftUpLeg", "l_knee": "LeftLeg",
       "l_ank": "LeftFoot", "l_toe": "LeftToeBase+", "r_hip": "RightUpLeg", "r_knee": "RightLeg",
       "r_ank": "RightFoot", "r_toe": "RightToeBase+"}
STYLE = {"pelvis": "Hips", "neck": "Neck", "head": "Head", "top": "Head+", "l_sho": "LeftShoulder",
         "l_elb": "LeftElbow", "l_wri": "LeftWrist", "l_hand": "LeftWrist+", "r_sho": "RightShoulder",
         "r_elb": "RightElbow", "r_wri": "RightWrist", "r_hand": "RightWrist+", "l_hip": "LeftHip",
         "l_knee": "LeftKnee", "l_ank": "LeftAnkle", "l_toe": "LeftToe+", "r_hip": "RightHip", "r_knee": "RightKnee",
         "r_ank": "RightAnkle", "r_toe": "RightToe+"}


def read(path) -> tuple[list[str], np.ndarray, np.ndarray, float]:
    """(joint names, parents, world positions (T, joints, 3), seconds per frame). End sites are named <joint>+."""
    text = pathlib.Path(path).read_text(errors="replace")
    head, motion = text.split("MOTION", 1)
    names, parents, offsets, channels, stack = [], [], [], [], []
    for line in head.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT", "End"):
            names.append(names[stack[-1]] + "+" if w[0] == "End" else w[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0] * 3)
            channels.append([])
            current = len(names) - 1
        elif w[0] == "{":
            stack.append(current)
        elif w[0] == "}":
            stack.pop()
        elif w[0] == "OFFSET":
            offsets[current] = [float(x) for x in w[1:4]]
        elif w[0] == "CHANNELS":
            channels[current] = w[2:]
    dt = float(re.search(r"Frame Time:\s*([\d.eE+-]+)", motion).group(1))
    rows = motion.split("Frame Time:", 1)[1].split("\n", 1)[1]
    data = np.array(rows.split(), dtype=np.float64).reshape(-1, sum(len(c) for c in channels))

    T, n = len(data), len(names)
    pos, rot = np.zeros((T, n, 3)), np.zeros((T, n, 3, 3))
    at = 0
    for j in range(n):
        local, shift = np.broadcast_to(np.eye(3), (T, 3, 3)), np.broadcast_to(np.array(offsets[j]), (T, 3)).copy()
        for c in channels[j]:
            v = data[:, at]
            at += 1
            axis = "XYZ".index(c[0])
            if c.endswith("position"):
                shift[:, axis] = v
            else:
                local = local @ _axis_rotation(axis, np.radians(v))
        p = parents[j]
        if p < 0:
            rot[:, j], pos[:, j] = local, shift
        else:
            rot[:, j] = rot[:, p] @ local
            pos[:, j] = pos[:, p] + np.einsum("tij,tj->ti", rot[:, p], shift)
    return names, np.array(parents), pos, dt


def _axis_rotation(axis: int, a: np.ndarray) -> np.ndarray:
    R = np.zeros((len(a), 3, 3))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    c, s = np.cos(a), np.sin(a)
    R[:, axis, axis] = 1
    R[:, i, i], R[:, j, j], R[:, i, j], R[:, j, i] = c, c, -s, s
    return R


def load(path, fps: float = 30.0) -> dict:
    """Common form of a clip: positions (T, 20, 3), forward speed, turning speed; lengths in leg lengths."""
    names, _, pos, dt = read(path)
    table = CMU if "LeftUpLeg" in names else STYLE
    index = []
    for joint in JOINTS:
        name = table[joint]
        index.append(names.index(name if name in names else name.rstrip("+")))
    P = pos[:, index]
    # The first CMU frame is a T-pose that is not part of the recording.
    if table is CMU:
        P = P[1:]
    t_old = np.arange(len(P)) * dt
    t_new = np.arange(0, t_old[-1], 1 / fps)
    if dt < 0.7 / fps:  # recorded faster than we need: blur a little before taking fewer frames
        P = gaussian_filter1d(P, 0.4 / (fps * dt), axis=0, mode="nearest")
    P = np.stack([np.interp(t_new, t_old, P[:, j, k]) for j in range(P.shape[1]) for k in range(3)], 1)
    P = P.reshape(len(t_new), len(JOINTS), 3)

    seg = lambda a, b: np.linalg.norm(P[:, J[a]] - P[:, J[b]], axis=1).mean()
    leg = np.mean([seg(s + "hip", s + "knee") + seg(s + "knee", s + "ank") for s in ("l_", "r_")])
    P = P / leg
    # Heading: from the hip and shoulder lines, smoothed so that the sway of each step stays in the motion.
    left = (P[:, J["l_hip"]] - P[:, J["r_hip"]]) + (P[:, J["l_sho"]] - P[:, J["r_sho"]])
    forward = np.stack([left[:, 2] * -1, left[:, 0]], 1)  # (x, z) of left x up
    toes = sum(P[:, J[s + "toe"]] - P[:, J[s + "ank"]] for s in ("l_", "r_"))[:, [0, 2]]
    if (forward * toes).sum() < 0:
        forward = -forward
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    heading = gaussian_filter1d(heading, 0.35 * fps, mode="nearest")
    f = np.stack([np.cos(heading), np.sin(heading)], 1)
    ground = np.percentile(np.minimum(P[:, J["l_toe"], 1], P[:, J["r_toe"], 1]), 5)
    root = gaussian_filter1d(P[:, J["pelvis"]][:, [0, 2]], 0.35 * fps, axis=0, mode="nearest")
    flat = P[:, :, [0, 2]] - root[:, None]
    out = np.empty_like(P)
    out[..., 0] = np.einsum("tjk,tk->tj", flat, f)
    out[..., 1] = P[..., 1] - ground
    out[..., 2] = np.einsum("tjk,tk->tj", flat, np.stack([f[:, 1], -f[:, 0]], 1))
    if (out[:, J["l_hip"], 2] - out[:, J["r_hip"], 2]).mean() < 0:
        out[..., 2] *= -1
    # Feet: measure the tilt against this person's flat foot, so that "flat" is exactly horizontal in every clip.
    for s in ("l_", "r_"):
        foot = out[:, J[s + "toe"]] - out[:, J[s + "ank"]]
        tilt = np.arctan2(foot[:, 1], np.hypot(foot[:, 0], foot[:, 2]))
        low = out[:, J[s + "ank"], 1] <= np.percentile(out[:, J[s + "ank"], 1], 25)
        tilt, side = tilt - np.median(tilt[low]), np.arctan2(foot[:, 2], foot[:, 0])
        length = np.linalg.norm(foot, axis=1).mean()
        out[:, J[s + "toe"]] = out[:, J[s + "ank"]] + length * np.stack(
            [np.cos(tilt) * np.cos(side), np.sin(tilt), np.cos(tilt) * np.sin(side)], 1)
    speed = np.einsum("tk,tk->t", np.gradient(root, axis=0) * fps, f)
    return {"pos": out, "speed": speed, "turn": np.gradient(heading) * fps, "fps": fps}
