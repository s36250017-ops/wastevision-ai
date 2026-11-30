"""TAHAP 3 - Preprocessing: validasi label, kelompokkan duplikat, split ulang 70/20/10.

Contoh:  python prepare_dataset.py --data /content/raw --out /content/dataset --organic-verified
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dataset_utils import FINAL_NAMES, check_source_names, find_root, scan, source_key

RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(values: np.ndarray) -> np.ndarray:
    return _POP[values.view(np.uint8).reshape(values.shape + (8,))].sum(axis=-1)


def group_records(records, threshold: int = 4) -> list[list[int]]:
    """Satukan gambar yang berasal dari foto yang sama agar tidak tersebar lintas split."""
    uf = UnionFind(len(records))
    first_md5, first_source = {}, {}
    for i, r in enumerate(records):
        uf.union(first_md5.setdefault(r.md5, i), i)
        key = source_key(r.image)
        if key:
            uf.union(first_source.setdefault(key, i), i)
    if threshold >= 0:
        base = np.array([r.hashes[0] for r in records], dtype=np.uint64)
        for i, r in enumerate(records):
            variants = np.array(r.hashes, dtype=np.uint64)
            rest = base[i + 1:]
            if not rest.size:
                continue
            dist = popcount64(rest[None, :] ^ variants[:, None]).min(axis=0)
            for j in np.nonzero(dist <= threshold)[0]:
                uf.union(i, i + 1 + int(j))
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[uf.find(i)].append(i)
    return list(groups.values())


def stratified_group_split(records, groups, seed: int = 42) -> dict[int, str]:
    """Split multi-label berbasis grup. Kelas paling langka dibagikan lebih dulu."""
    n = len(FINAL_NAMES)

    def vector(idx):
        v = np.zeros(n + 1)  # 6 kelas (jumlah gambar yang memuatnya) + total gambar
        for i in idx:
            for c in {b[0] for b in records[i].boxes}:
                v[c] += 1
        v[n] = len(idx)
        return v

    vectors = [vector(g) for g in groups]
    total = np.sum(vectors, axis=0)
    target = {s: total * r for s, r in RATIOS.items()}
    current = {s: np.zeros(n + 1) for s in RATIOS}
    rng = np.random.default_rng(seed)
    remaining = set(range(len(groups)))
    tie = rng.permutation(len(groups))
    assignment = {}
    left = total.copy()
    while remaining:
        present = [c for c in range(n) if left[c] > 0]
        if present:
            rare = min(present, key=lambda c: left[c])
            batch = [g for g in remaining if vectors[g][rare] > 0]
        else:
            rare, batch = n, list(remaining)
        batch.sort(key=lambda g: (-vectors[g][n], tie[g]))
        for g in batch:
            def need(split):
                col = lambda k: (target[split][k] - current[split][k]) / max(target[split][k], 1)
                return (col(rare), col(n))
            best = max(RATIOS, key=need)
            assignment[g] = best
            current[best] += vectors[g]
            left -= vectors[g]
            remaining.remove(g)
    return {i: assignment[g] for g, idx in enumerate(groups) for i in idx}


def check_no_leakage(records, groups, split_of):
    for g in groups:
        if len({split_of[i] for i in g}) != 1:
            raise AssertionError("DATA LEAKAGE: satu grup tersebar di beberapa split")
    owner = {}
    for i, r in enumerate(records):
        if owner.setdefault(r.md5, split_of[i]) != split_of[i]:
            raise AssertionError("DATA LEAKAGE: file identik di beberapa split")


def prepare(records, out: Path, seed=42, threshold=4):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} tidak kosong. Hapus dulu agar sisa split lama tidak tercampur.")
    usable = [r for r in records if r.usable]
    excluded = [r for r in records if not r.usable]

    # File yang identik byte demi byte hanya disimpan satu kali.
    unique, seen = [], {}
    conflicts = duplicates = 0
    for r in usable:
        if r.md5 in seen:
            duplicates += 1
            conflicts += sorted(r.boxes) != sorted(seen[r.md5].boxes)
            continue
        seen[r.md5] = r
        unique.append(r)

    print(f"Mengelompokkan {len(unique)} gambar (ambang dHash = {threshold}) ...")
    groups = group_records(unique, threshold)
    largest = max(map(len, groups))
    print(f"  {len(groups)} grup, grup terbesar berisi {largest} gambar")
    if largest > 0.05 * len(unique):
        print("PERINGATAN: ada grup yang sangat besar. Periksa; coba --hash-threshold 2.")
    split_of = stratified_group_split(unique, groups, seed)
    check_no_leakage(unique, groups, split_of)

    group_of = {i: gid for gid, g in enumerate(groups) for i in g}
    manifest, used = [], set()
    for i, r in enumerate(unique):
        split = split_of[i]
        stem = r.image.stem
        if (split, stem) in used:
            stem = f"{stem}_{r.md5[:8]}"
        used.add((split, stem))
        img_dir, lbl_dir = out / split / "images", out / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.image, img_dir / f"{stem}{r.image.suffix.lower()}")
        (lbl_dir / f"{stem}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in r.boxes))
        manifest.append({"split": split, "file": stem, "source_split": r.split,
                         "source_file": r.image.name, "group": group_of[i], "md5": r.md5})
    pd.DataFrame(manifest).to_csv(out / "split_manifest.csv", index=False)
    pd.DataFrame([{"split": r.split, "file": r.image.name, "reason": "; ".join(r.errors)}
                  for r in excluded], columns=["split", "file", "reason"]
                 ).to_csv(out / "excluded.csv", index=False)

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "train/images", "val": "val/images",
        "test": "test/images", "names": dict(enumerate(FINAL_NAMES)),
    }, sort_keys=False))

    objects = {s: Counter() for s in RATIOS}
    for i, r in enumerate(unique):
        objects[split_of[i]].update(FINAL_NAMES[b[0]] for b in r.boxes)
    report = {
        "total_scanned": len(records), "excluded": len(excluded),
        "exact_duplicates_removed": duplicates, "duplicates_with_conflicting_labels": conflicts,
        "groups": len(groups), "largest_group": largest,
        "safe_fixes": dict(Counter(n for r in unique for n in r.notes)),
        "images_per_split": dict(Counter(split_of.values())),
        "objects_per_split": {s: dict(c) for s, c in objects.items()},
        "seed": seed, "hash_threshold": threshold,
    }
    (out / "prepare_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    absent = [(s, n) for s in RATIOS for n in FINAL_NAMES if objects[s][n] == 0]
    if absent:
        raise RuntimeError(f"Ada kelas yang tidak muncul pada split: {absent}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hash-threshold", type=int, default=4, help="-1 untuk menonaktifkan")
    ap.add_argument("--organic-verified", action="store_true",
                    help="Nyatakan bahwa audit_biodegradable.png sudah Anda periksa.")
    args = ap.parse_args()
    if not args.organic_verified:
        raise SystemExit("Periksa audit_biodegradable.png (hasil eda.py). Jika isinya memang sampah "
                         "organik, jalankan ulang dengan --organic-verified.")
    root = find_root(args.data)
    check_source_names(root)
    prepare(scan(root), args.out, args.seed, args.hash_threshold)
