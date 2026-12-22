"""Figures for the README.

  python tools/figures.py --eval docs/eval_heldout.json --out docs
  python tools/figures.py --pipeline samples/photos/tag_shadow.jpg --out docs
  python tools/figures.py --real-photo my_card.jpg --out docs        # before / after of a real photo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tagfix.detect import draw_detection  # noqa: E402
from tagfix.pipeline import process  # noqa: E402

# categorical slots 1-4 of the reference palette (validated for adjacent bars), in fixed order
SERIES = [("raw photo|psm11", "Raw photo (no rectification)", "#257de0"),
          ("rectified|psm11", "Rectified only", "#f47230"),
          ("wb_clahe|psm11", "Rectified + white balance + CLAHE (the brief)", "#00b894"),
          ("flat_clahe|psm11", "Rectified + illumination flattening + CLAHE", "#f2a600")]
CONDS = ["even", "sun", "shadow", "glare", "mixed"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def label(img, text):
    out = cv2.copyMakeBorder(img, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(out, text, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2, cv2.LINE_AA)
    return out


def fit(img, w):
    return cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)


def pipeline_figure(photo, out):
    img = cv2.imread(str(photo))
    r = process(img, read_text=True)
    W = 640
    a = label(fit(draw_detection(img, r.detection), W), "1. photo + outline found")
    b = label(fit(r.card, W), "2. rectified (homography)")
    c = label(fit(r.natural, W), "3a. natural: white balance + CLAHE")
    d = label(fit(r.readable, W), "3b. readable: flattening + CLAHE")
    right = cv2.vconcat([b, c, d])
    left = a if a.shape[0] >= right.shape[0] else cv2.copyMakeBorder(a, 0, right.shape[0] - a.shape[0], 0, 0,
                                                                        cv2.BORDER_CONSTANT, value=(255, 255, 255))
    if right.shape[0] < left.shape[0]:
        right = cv2.copyMakeBorder(right, 0, left.shape[0] - right.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                                   value=(255, 255, 255))
    fig = cv2.hconcat([left, np.full((left.shape[0], 16, 3), 255, np.uint8), right])
    cv2.imwrite(str(out / "pipeline.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 88])


def ocr_chart(eval_json, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.loads(Path(eval_json).read_text())
    groups = CONDS + ["all"]
    fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=150)
    n = len(SERIES)
    bw = 0.8 / n
    for i, (key, name, col) in enumerate(SERIES):
        vals = []
        for g in groups:
            rr = [r for r in rows if (g == "all" or r["condition"] == g) and key in r["ocr"]]
            vals.append(100 * sum(r["ocr"][key]["exact"] for r in rr) / max(1, sum(r["ocr"][key]["n"] for r in rr)))
        x = np.arange(len(groups)) + (i - (n - 1) / 2) * bw
        ax.bar(x, vals, bw, color=col, edgecolor="white", linewidth=1.5, label=name, zorder=2)
        if key.startswith("flat_clahe"):                    # direct labels on the headline series only
            for xi, v in zip(x, vals):
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([g if g != "all" else "all 60" for g in groups], color=TEXT, fontsize=10)
    ax.set_ylabel("printed fields read exactly (%)", color=TEXT2, fontsize=9)
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="y", colors=TEXT2, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_title("Tesseract OCR on 60 held-out photos, by lighting condition (5 fields per card)",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out / "ocr_by_condition.png", facecolor="white")


def real_figure(photo, out):
    img = cv2.imread(str(photo))
    r = process(img, read_text=True, width=1200)
    W = 600
    a = label(fit(draw_detection(img, r.detection), W), "real photo + outline")
    b = label(fit(r.natural, W), "natural")
    c = label(fit(r.readable, W), "readable")
    top = a
    right = cv2.vconcat([b, c])
    h = max(top.shape[0], right.shape[0])
    pad = lambda x: cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(str(out / "real_card.jpg"), cv2.hconcat([pad(top), np.full((h, 16, 3), 255, np.uint8), pad(right)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path)
    ap.add_argument("--pipeline", type=Path)
    ap.add_argument("--real-photo", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.pipeline:
        pipeline_figure(a.pipeline, a.out)
    if a.eval:
        ocr_chart(a.eval, a.out)
    if a.real_photo:
        real_figure(a.real_photo, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
