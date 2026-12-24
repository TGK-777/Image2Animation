"""A rigged 3D character from a VRM file: load it, put it in a motion-capture pose, draw it from any side.

Why 3D: one character can be drawn from the front AND from the side, in any pose, with the exact place of every
joint and body part. That gives training pairs with a known right answer. Drawing runs on the processor (numba).
"""
from __future__ import annotations

import json
import pathlib
import struct
from dataclasses import dataclass, field

import cv2
import numpy as np
from numba import njit, prange

PARTS = ("torso", "head", "uarm_l", "farm_l", "uarm_r", "farm_r", "thigh_l", "shin_l", "foot_l",
         "thigh_r", "shin_r", "foot_r")  # label in the part map = index + 1; 0 is background
_PART_OF = {"hips": 0, "spine": 0, "chest": 0, "upperChest": 0, "leftShoulder": 0, "rightShoulder": 0, "neck": 0,
            "head": 1, "jaw": 1, "leftEye": 1, "rightEye": 1,
            "leftUpperArm": 2, "leftLowerArm": 3, "leftHand": 3, "rightUpperArm": 4, "rightLowerArm": 5, "rightHand": 5,
            "leftUpperLeg": 6, "leftLowerLeg": 7, "leftFoot": 8, "leftToes": 8,
            "rightUpperLeg": 9, "rightLowerLeg": 10, "rightFoot": 11, "rightToes": 11}
_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# Limb bones that are turned to point where the recorded person's bone points: bone -> (child, from joint, to joint).
_LIMBS = [("leftUpperArm", "leftLowerArm", "l_sho", "l_elb"), ("leftLowerArm", "leftHand", "l_elb", "l_wri"),
          ("rightUpperArm", "rightLowerArm", "r_sho", "r_elb"), ("rightLowerArm", "rightHand", "r_elb", "r_wri"),
          ("leftUpperLeg", "leftLowerLeg", "l_hip", "l_knee"), ("leftLowerLeg", "leftFoot", "l_knee", "l_ank"),
          ("leftFoot", "leftToes", "l_ank", "l_toe"),
          ("rightUpperLeg", "rightLowerLeg", "r_hip", "r_knee"), ("rightLowerLeg", "rightFoot", "r_knee", "r_ank"),
          ("rightFoot", "rightToes", "r_ank", "r_toe")]


@dataclass
class Character:
    name: str
    licence: str
    verts: np.ndarray      # (V, 3) rest position, in the character's own frame: forward, up, left; height 1
    normals: np.ndarray
    uv: np.ndarray
    faces: np.ndarray      # (F, 3)
    face_mat: np.ndarray   # (F,)
    joints: np.ndarray     # (V, 4) node index
    weights: np.ndarray    # (V, 4)
    part_w: np.ndarray     # (V, 12)
    parent: np.ndarray     # per node
    order: list            # nodes, parents first
    rest: np.ndarray       # (N, 3) rest position of each node
    bone: dict             # humanoid bone -> node
    textures: list         # RGBA uint8 per material
    alpha_test: np.ndarray
    head: dict = field(default_factory=dict)
    toe_reach: dict = field(default_factory=dict)  # ankle to toe tip, at rest


def _accessor(g, blob, i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    dt, w = np.dtype(_DTYPE[a["componentType"]]), _WIDTH[a["type"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride") or dt.itemsize * w
    raw = np.frombuffer(blob, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * w, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * w), (stride, 1))
    out = np.ascontiguousarray(rows).view(dt).reshape(a["count"], w)
    if a.get("normalized") and dt.kind in "ui":
        out = out / np.iinfo(dt).max
    return out


def _local(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * np.array(node.get("scale", (1, 1, 1)))
    M[:3, 3] = node.get("translation", (0, 0, 0))
    return M


def load(path) -> Character:
    data = pathlib.Path(path).read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    g = json.loads(data[20:20 + n])
    blob = data[20 + n + 8:]
    vrm = g["extensions"].get("VRM") or g["extensions"]["VRMC_vrm"]
    hb = vrm["humanoid"]["humanBones"]
    bone = {h["bone"]: h["node"] for h in hb} if isinstance(hb, list) else {k: v["node"] for k, v in hb.items()}
    nodes = g["nodes"]
    parent = np.full(len(nodes), -1)
    for i, nd in enumerate(nodes):
        for c in nd.get("children", ()):
            parent[c] = i
    order, todo = [], [i for i in range(len(nodes)) if parent[i] < 0]
    while todo:
        i = todo.pop()
        order.append(i)
        todo += nodes[i].get("children", [])
    G = np.zeros((len(nodes), 4, 4))
    for i in order:
        G[i] = _local(nodes[i]) if parent[i] < 0 else G[parent[i]] @ _local(nodes[i])

    textures, alpha_test = [], []
    for m in g.get("materials", [{}]):
        pbr = m.get("pbrMetallicRoughness", {})
        colour = np.array(pbr.get("baseColorFactor", (1, 1, 1, 1)), float)
        tex = np.full((4, 4, 4), 255, np.uint8)
        if "baseColorTexture" in pbr:
            im = g["images"][g["textures"][pbr["baseColorTexture"]["index"]]["source"]]
            v = g["bufferViews"][im["bufferView"]]
            raw = np.frombuffer(blob, np.uint8, v["byteLength"], v.get("byteOffset", 0))
            t = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
            if t is not None:
                if t.ndim == 2:
                    t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
                t = t[..., [2, 1, 0]] if t.shape[2] == 3 else t[..., [2, 1, 0, 3]]
                tex = t if t.shape[2] == 4 else np.dstack([t, np.full(t.shape[:2], 255, np.uint8)])
        if not np.allclose(colour, 1):  # factors are linear light, textures are sRGB
            tex = (tex * np.r_[np.clip(colour[:3], 0, 1) ** (1 / 2.2), colour[3]]).clip(0, 255).astype(np.uint8)
        textures.append(np.ascontiguousarray(tex))
        alpha_test.append(m.get("alphaMode", "OPAQUE") != "OPAQUE")

    P, N, UV, F, FM, JN, WT = [], [], [], [], [], [], []
    count = 0
    for ni, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        skin = g["skins"][nd["skin"]] if "skin" in nd else None
        for pr in g["meshes"][nd["mesh"]]["primitives"]:
            at = pr["attributes"]
            if pr.get("mode", 4) != 4 or "NORMAL" not in at:
                continue
            v = _accessor(g, blob, at["POSITION"]).astype(float)
            nm = _accessor(g, blob, at["NORMAL"]).astype(float)
            uv = _accessor(g, blob, at["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in at else np.zeros((len(v), 2))
            f = _accessor(g, blob, pr["indices"]).reshape(-1, 3) if "indices" in pr else np.arange(len(v)).reshape(-1, 3)
            if skin and "JOINTS_0" in at:
                j = np.array(skin["joints"])[_accessor(g, blob, at["JOINTS_0"]).astype(int)]
                w = _accessor(g, blob, at["WEIGHTS_0"]).astype(float)
                w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
                ibm = _accessor(g, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                M = np.tile(np.eye(4), (len(nodes), 1, 1))
                for k, node in enumerate(skin["joints"]):
                    M[node] = G[node] @ ibm[k]
                T = np.einsum("vk,vkab->vab", w, M[j])
            else:
                j, w = np.full((len(v), 4), ni), np.tile([1.0, 0, 0, 0], (len(v), 1))
                T = np.tile(G[ni], (len(v), 1, 1))
            P.append(np.einsum("vab,vb->va", T[:, :3, :3], v) + T[:, :3, 3])
            N.append(np.einsum("vab,vb->va", T[:, :3, :3], nm))
            UV.append(uv), F.append(f.astype(np.int64) + count), JN.append(j), WT.append(w)
            FM.append(np.full(len(f), pr.get("material", 0)))
            count += len(v)
    P, N = np.vstack(P), np.vstack(N)
    rest = G[:, :3, 3]

    # The character's own frame: forward from the feet, left from the shoulders, up is y.
    left = rest[bone["leftUpperArm"]] - rest[bone["rightUpperArm"]]
    left = np.array([left[0], 0, left[2]]) / np.linalg.norm(left[[0, 2]])
    forward = np.cross(left, [0, 1, 0])
    toes = rest[bone["leftToes"]] - rest[bone["leftFoot"]] if "leftToes" in bone else forward
    if forward @ toes < 0:
        raise ValueError("left and right are mixed up in this file")
    B = np.stack([forward, [0, 1, 0], left])
    low, high = P[:, 1].min(), P[:, 1].max()
    centre = np.array([rest[bone["hips"]][0], low, rest[bone["hips"]][2]])
    k = 1 / (high - low)
    P, rest = ((P - centre) @ B.T) * k, ((rest - centre) @ B.T) * k
    N = N @ B.T
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

    owner = np.zeros(len(nodes), int)  # body part of each node: its nearest humanoid ancestor's
    named = {node: _PART_OF[b] for b, node in bone.items() if b in _PART_OF}
    for b, node in bone.items():  # fingers and toes: same part as the hand or foot above them
        if b not in _PART_OF:
            named[node] = 3 if b.startswith("left") else 5
    for i in order:
        owner[i] = named[i] if i in named else owner[parent[i]] if parent[i] >= 0 else 0
    joints, weights = np.vstack(JN), np.vstack(WT)
    part_w = np.zeros((len(P), len(PARTS)))
    for c in range(joints.shape[1]):
        np.add.at(part_w, (np.arange(len(P)), owner[joints[:, c]]), weights[:, c])
    ch = Character(pathlib.Path(path).stem, str(vrm["meta"].get("licenseName") or vrm["meta"].get("licenseUrl", "")),
                   P, N, np.vstack(UV), np.vstack(F), np.concatenate(FM), joints, weights, part_w, parent, order, rest,
                   bone, textures, np.array(alpha_test))
    hv = P[part_w[:, 1] > 0.6]
    top = hv if len(hv) > 20 else P[P[:, 1] > rest[bone["head"]][1]]
    ch.head = {"centre": (np.percentile(top, 2, axis=0) + np.percentile(top, 98, axis=0)) / 2,
               "size": np.percentile(top, 98, axis=0) - np.percentile(top, 2, axis=0)}
    for s, S, part in (("l", "left", 8), ("r", "right", 11)):
        ankle, v = rest[bone[S + "Foot"]], P[part_w[:, part] > 0.5]
        ch.toe_reach[s] = np.array([np.percentile(v[:, 0], 97), v[:, 1].min() + 0.012, np.median(v[:, 2])]) - ankle \
            if len(v) > 5 else np.array([0.06, -0.03, 0])
    return ch


def _align(a, b):
    """Smallest rotation that turns direction a into direction b."""
    a, b = a / max(np.linalg.norm(a), 1e-9), b / max(np.linalg.norm(b), 1e-9)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        axis = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _frame(up, left):
    u = up / np.linalg.norm(up)
    s = left - (left @ u) * u
    s /= np.linalg.norm(s)
    return np.stack([np.cross(s, u) * -1, u, s], 1)  # columns: forward, up, left


def pose(ch: Character, person: np.ndarray, index: dict):
    """person: (20, 3) recorded joints (forward, up, left). Returns posed vertices, normals and joint positions."""
    q = lambda n: person[index[n]]
    D = np.tile(np.eye(3), (len(ch.parent), 1, 1))
    hips = _frame(q("neck") - q("pelvis"), q("l_hip") - q("r_hip"))
    chest = _frame(q("neck") - q("pelvis"), q("l_sho") - q("r_sho"))
    if np.linalg.det(hips) < 0:
        hips[:, 0] *= -1
    if np.linalg.det(chest) < 0:
        chest[:, 0] *= -1
    # Spine bones share the bend: half on the way, all of it at the chest.
    spine_dir = ch.rest[ch.bone["neck" if "neck" in ch.bone else "head"]] - ch.rest[ch.bone["hips"]]
    straight = _align(spine_dir, np.array([0, 1.0, 0]))
    goal = {"hips": hips @ straight, "chest": chest @ straight, "upperChest": chest @ straight}
    U, _, Vt = np.linalg.svd((hips + chest) / 2)
    goal["spine"] = (U @ Vt) @ straight
    if "chest" not in ch.bone and "upperChest" not in ch.bone:
        goal["spine"] = chest @ straight
    limb = {b: (c, s, e) for b, c, s, e in _LIMBS if c in ch.bone}
    at = {node: b for b, node in ch.bone.items()}
    pos = ch.rest.copy()
    for i in ch.order:
        p = ch.parent[i]
        above = D[p] if p >= 0 else np.eye(3)
        if p >= 0:
            pos[i] = pos[p] + above @ (ch.rest[i] - ch.rest[p])
        b = at.get(i)
        if b in goal:
            D[i] = goal[b]
        elif b in limb:
            c, s, e = limb[b]
            # A standing foot is flat, whatever the angle of its bone.
            rest_dir = np.array([1.0, 0, 0]) if b.endswith("Foot") else ch.rest[ch.bone[c]] - ch.rest[i]
            D[i] = _align(above @ rest_dir, q(e) - q(s)) @ above
        elif b == "head":
            D[i] = _align(above @ np.array([0, 1.0, 0]), 0.5 * (q("top") - q("head")) / np.linalg.norm(q("top") - q("head"))
                          + 0.5 * (above @ np.array([0, 1.0, 0]))) @ above
        else:
            D[i] = above
    V = np.zeros_like(ch.verts)
    N = np.zeros_like(ch.verts)
    for c in range(ch.joints.shape[1]):
        j, w = ch.joints[:, c], ch.weights[:, c:c + 1]
        V += w * (pos[j] + np.einsum("vab,vb->va", D[j], ch.verts - ch.rest[j]))
        N += w * np.einsum("vab,vb->va", D[j], ch.normals)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

    def at_bone(b):
        return pos[ch.bone[b]]

    H = D[ch.bone["head"]]
    head_c = at_bone("head") + H @ (ch.head["centre"] - ch.rest[ch.bone["head"]])
    joints = {"pelvis": (at_bone("leftUpperLeg") + at_bone("rightUpperLeg")) / 2,
              "neck": (at_bone("leftUpperArm") + at_bone("rightUpperArm")) / 2,
              "head_c": head_c, "nose": head_c + H @ np.array([ch.head["size"][0] / 2, 0, 0]),
              "head_top": head_c + H @ np.array([0, ch.head["size"][1] / 2, 0])}
    for s, S in (("l", "left"), ("r", "right")):
        joints |= {f"{s}_sho": at_bone(S + "UpperArm"), f"{s}_elb": at_bone(S + "LowerArm"),
                   f"{s}_wri": at_bone(S + "Hand"), f"{s}_hip": at_bone(S + "UpperLeg"),
                   f"{s}_knee": at_bone(S + "LowerLeg"), f"{s}_ank": at_bone(S + "Foot")}
        joints[f"{s}_toe"] = at_bone(S + "Foot") + D[ch.bone[S + "Foot"]] @ ch.toe_reach[s]
    return V, N, joints


@njit(parallel=True, cache=True)
def _raster(x, y, z, faces, uv, face_mat, alpha_test, tex, tex_at, tex_h, tex_w, H, W, bands):
    tri = np.full((H, W), -1, np.int32)
    depth = np.full((H, W), -1e9, np.float32)
    bary = np.zeros((H, W, 2), np.float32)
    rows = (H + bands - 1) // bands
    for b in prange(bands):
        lo, hi = b * rows, min(H, (b + 1) * rows)
        for f in range(len(faces)):
            i, j, k = faces[f]
            y0, y1 = max(lo, int(np.floor(min(y[i], y[j], y[k])))), min(hi - 1, int(np.ceil(max(y[i], y[j], y[k]))))
            if y0 > y1:
                continue
            x0, x1 = max(0, int(np.floor(min(x[i], x[j], x[k])))), min(W - 1, int(np.ceil(max(x[i], x[j], x[k]))))
            det = (x[j] - x[i]) * (y[k] - y[i]) - (x[k] - x[i]) * (y[j] - y[i])
            if abs(det) < 1e-9:
                continue
            m = face_mat[f]
            for r in range(y0, y1 + 1):
                for c in range(x0, x1 + 1):
                    px, py = c + 0.5 - x[i], r + 0.5 - y[i]
                    u = (px * (y[k] - y[i]) - py * (x[k] - x[i])) / det
                    v = (py * (x[j] - x[i]) - px * (y[j] - y[i])) / det
                    if u < 0 or v < 0 or u + v > 1:
                        continue
                    d = (1 - u - v) * z[i] + u * z[j] + v * z[k]
                    if d <= depth[r, c]:
                        continue
                    if alpha_test[m]:
                        tu = (1 - u - v) * uv[i, 0] + u * uv[j, 0] + v * uv[k, 0]
                        tv = (1 - u - v) * uv[i, 1] + u * uv[j, 1] + v * uv[k, 1]
                        tx = int((tu - np.floor(tu)) * tex_w[m]) % tex_w[m]
                        ty = int((tv - np.floor(tv)) * tex_h[m]) % tex_h[m]
                        if tex[tex_at[m] + 4 * (ty * tex_w[m] + tx) + 3] < 128:
                            continue
                    depth[r, c], tri[r, c] = d, f
                    bary[r, c, 0], bary[r, c, 1] = u, v
    return tri, depth, bary


def draw(ch: Character, V, N, joints: dict, yaw: float, size=(512, 768), scale=600.0, ground=720.0, centre=None,
         supersample=2):
    """Orthographic picture. yaw 0 = front, 90 = side view facing right, -90 = side view facing left.

    Returns a dict: rgb (flat texture colour), normal, depth, alpha, parts (label map), kp ({joint: (x, y)}).
    """
    a = np.radians(yaw)
    right, toward = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
    s, (W, H) = supersample, size
    cx = W / 2 if centre is None else centre
    px = lambda p: ((p @ right) * scale + cx) * s
    py = lambda p: (ground - p[..., 1] * scale) * s
    flat = np.concatenate([t.reshape(-1) for t in ch.textures])
    tex_at = np.cumsum([0] + [t.size for t in ch.textures[:-1]])
    th, tw = np.array([t.shape[0] for t in ch.textures]), np.array([t.shape[1] for t in ch.textures])
    tri, depth, bary = _raster(px(V), py(V), V @ toward * scale * s, ch.faces, ch.uv, ch.face_mat, ch.alpha_test, flat,
                               tex_at, th, tw, H * s, W * s, 24)
    hit = tri >= 0
    f = ch.faces[tri[hit]]
    w = np.c_[1 - bary[hit].sum(1), bary[hit]]
    uv = np.einsum("pk,pkc->pc", w, ch.uv[f])
    m = ch.face_mat[tri[hit]]
    tx = ((uv[:, 0] % 1) * tw[m]).astype(int) % tw[m]
    ty = ((uv[:, 1] % 1) * th[m]).astype(int) % th[m]
    base = tex_at[m] + 4 * (ty * tw[m] + tx)
    rgb = np.zeros((H * s, W * s, 3), np.float32)
    rgb[hit] = np.stack([flat[base], flat[base + 1], flat[base + 2]], 1)
    normal = np.zeros((H * s, W * s, 3), np.float32)
    n = np.einsum("pk,pkc->pc", w, N[f])
    n = np.stack([n @ right, n[:, 1], n @ toward], 1)
    n *= np.where(n[:, 2:3] < 0, -1, 1)
    normal[hit] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    parts = np.zeros((H * s, W * s), np.uint8)
    parts[hit] = np.einsum("pk,pkc->pc", w, ch.part_w[f]).argmax(1) + 1
    kp = {k: (float(px(p) / s), float(py(p) / s)) for k, p in joints.items()}
    return {"rgb": rgb, "normal": normal, "depth": np.where(hit, depth / s, np.nan), "alpha": hit, "parts": parts, "kp": kp,
            "supersample": s}
