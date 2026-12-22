#!/usr/bin/env python3
"""Scan, de-duplicate, split and cache the datasets once; every experiment then reads the cache.

  # full scale (Colab/Kaggle): all 18k PlantVillage tomato images
  python tools/prepare_data.py --plantvillage /path/plantvillage --plantdoc /path/PlantDoc-Dataset --out data/cache

  # what the local CPU runs in the README used: 300 images per class
  python tools/prepare_data.py --plantvillage ... --plantdoc ... --max-per-class 300 --out data/cache300

Writes pv_train / pv_val / pv_test (stratified, seeded) from PlantVillage and `field` from
PlantDoc (every usable tomato field photo; never used for training except in the few-shot
experiment), plus `own` from --own if you photographed local leaves.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leafdx.data import build_cache, dedupe, scan, split  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plantvillage", type=Path, required=True)
    ap.add_argument("--plantdoc", type=Path, help="PlantDoc root (field photos: the domain-shift test)")
    ap.add_argument("--own", type=Path, help="your own photos, one folder per disease")
    ap.add_argument("--out", type=Path, default=Path("data/cache"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--max-per-class", type=int)
    ap.add_argument("--fractions", type=float, nargs=3, default=(0.6, 0.15, 0.25), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--min-field-per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    items = scan(a.plantvillage)
    if not items:
        raise SystemExit(f"no tomato class folders found under {a.plantvillage}")
    items, dup = dedupe(items)
    print(f"PlantVillage: {len(items)} images ({dup} exact duplicates dropped), {len(set(c for _, c in items))} classes")
    parts = split(items, tuple(a.fractions), a.seed, a.max_per_class)
    summary = {}
    for name, lst in parts.items():
        build_cache(lst, a.out, f"pv_{name}", a.size)
        summary[f"pv_{name}"] = dict(Counter(c for _, c in lst))
        print(f"  pv_{name}: {len(lst)}")
    for flag, name in ((a.plantdoc, "field"), (a.own, "own")):
        if flag is None:
            continue
        ext = scan(flag, require_crop=(name == "field"))
        ext, dup = dedupe(ext)
        n = Counter(c for _, c in ext)
        ext = [(p, c) for p, c in ext if n[c] >= a.min_field_per_class]
        dropped = sorted(c for c in n if n[c] < a.min_field_per_class)
        build_cache(ext, a.out, name, a.size)
        summary[name] = dict(Counter(c for _, c in ext))
        print(f"  {name}: {len(ext)} images" + (f" (classes with < {a.min_field_per_class} images dropped: {dropped})"
                                               if dropped else ""))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
