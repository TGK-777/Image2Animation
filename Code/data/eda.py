"""Data report for the interim: sizes, distributions, dimensions, missing and duplicate records, examples.

  python Code/data/eda.py --set amateur=.work/data/amateur sd15=.work/data/synthetic/sd15 ... --out Results/eda
"""
import argparse
import collections
import hashlib
import json
import pathlib

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SPLITS = ("train", "val", "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", required=True, help="name=folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report, hashes, examples = {}, collections.defaultdict(list), {}
    sets = dict(x.split("=", 1) for x in a.set)
    rng = np.random.default_rng(0)

    for name, folder in sets.items():
        folder = pathlib.Path(folder)
        rows = []
        for split in SPLITS:
            for line in (folder / f"{split}.jsonl").read_text().splitlines():
                r = json.loads(line)
                r["split"] = split
                r["path"] = folder / r["image"] if "image" in r else folder / "images" / r["file"]
                rows.append(r)
        sizes, joints_labelled, missing = [], [], 0
        for r in rows:
            if not r["path"].exists():
                missing += 1
                continue
            raw = r["path"].read_bytes()
            hashes[hashlib.md5(raw).hexdigest()].append((name, r["split"]))
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            sizes.append(img.shape[:2])
            joints_labelled.append(int(sum(r.get("vis", [1] * 17)[:17])))
        sizes = np.array(sizes)
        entry = {"images": len(rows), "splits": dict(collections.Counter(r["split"] for r in rows)),
                 "missing_files": missing, "height_px": [int(sizes[:, 0].min()), int(np.median(sizes[:, 0])),
                                                         int(sizes[:, 0].max())],
                 "width_px": [int(sizes[:, 1].min()), int(np.median(sizes[:, 1])), int(sizes[:, 1].max())],
                 "images_with_all_17_joints": round(float(np.mean(np.array(joints_labelled) == 17)), 4)}
        for key in ("build", "view", "style"):
            if key in rows[0]:
                entry[key] = dict(collections.Counter(r[key] for r in rows))
        report[name] = entry
        pick = rng.choice(len(rows), min(8, len(rows)), replace=False)
        tiles = []
        for i in pick:
            img = cv2.imread(str(rows[i]["path"]))
            k = 256 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=k, fy=k)
            tiles.append(cv2.copyMakeBorder(img, 0, 256 - img.shape[0], 0, 256 - img.shape[1],
                                            cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        examples[name] = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])

    dup = [v for v in hashes.values() if len(v) > 1]
    report["duplicates"] = {"identical_image_groups": len(dup),
                            "groups_spanning_two_splits": sum(len({s for _, s in v}) > 1 for v in dup)}
    (out / "eda.json").write_text(json.dumps(report, indent=1))
    for name, strip in examples.items():
        cv2.imwrite(str(out / f"examples_{name}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])

    keyed = [n for n in sets if "build" in report[n]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(list(sets), [report[n]["images"] for n in sets])
    axes[0].set_title("images per set")
    if keyed:
        first = report[keyed[0]]
        for ax, key in zip(axes[1:], ("build", "style")):
            ax.barh(list(first[key]), list(first[key].values()))
            ax.set_title(f"{key} ({keyed[0]})")
    fig.tight_layout()
    fig.savefig(out / "distributions.png", dpi=160)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
