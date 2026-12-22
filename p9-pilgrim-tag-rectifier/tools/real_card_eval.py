"""OCR accuracy on real photos of one card whose printed lines are known.

  python tools/real_card_eval.py my_card_photos/ --lines tools/msa_card_lines.json --out docs/real_cards

The same card photographed many times (angles, light, backgrounds). Every printed line is a
'field'; for each photo and each variant we report the character error rate of its best match
in the OCR text and how many lines were read exactly. Variants: the raw photo (best of 4
rotations), the rectified card, white balance + CLAHE (the brief's pipeline), and illumination
flattening + CLAHE. Also writes a contact sheet of the detections for checking by eye.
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
from tagfix import ocr  # noqa: E402
from tagfix.detect import draw_detection  # noqa: E402
from tagfix.light import enhance  # noqa: E402
from tagfix.pipeline import process  # noqa: E402

VARIANTS = ["raw photo", "rectified", "wb_clahe", "flat_clahe", "auto"]


def score(img, lines):
    text, conf = ocr.read(img, 11)
    sc = ocr.score_fields(lines, text)
    return (float(np.mean([min(1, v["cer"]) for v in sc.values()])), sum(v["exact"] for v in sc.values()),
            ocr.reading_score(text, conf))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--lines", type=Path, required=True, help="JSON {name: printed line}")
    ap.add_argument("--out", type=Path, default=Path("out/real_cards"))
    a = ap.parse_args(argv)
    if not ocr.available():
        print("needs Tesseract (see tagfix/ocr.py)")
        return 1
    lines = json.loads(a.lines.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    rows, sheet = [], []
    for p in sorted(x for x in a.folder.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        img = cv2.imread(str(p))
        r = process(img, read_text=True)
        res = {"photo": p.name, "found": r.detection.found, "kind": r.kind, "confidence": r.detection.support}
        best = None
        for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            s = score(img if rot is None else cv2.rotate(img, rot), lines)
            best = s if best is None or (s[1], -s[0]) > (best[1], -best[0]) else best   # best case for the baseline
        res["raw photo"] = best
        if r.detection.found:
            res["rectified"] = score(r.card, lines)
            res["wb_clahe"] = score(enhance(r.card, "wb_clahe"), lines)
            res["flat_clahe"] = score(r.readable, lines)
            res["auto"] = max(res["rectified"], res["flat_clahe"], key=lambda x: x[2])   # what the tool keeps
        rows.append(res)
        v = draw_detection(img, r.detection)
        s = 360 / max(v.shape[:2])
        sheet.append(cv2.copyMakeBorder(cv2.resize(v, None, fx=s, fy=s), 0, 360 - int(v.shape[0] * s), 0,
                                        360 - int(v.shape[1] * s), cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        print(f"{p.name:22s} found={r.detection.found} " + "  ".join(
            f"{k}: cer {res[k][0]:.2f} exact {res[k][1]}" for k in VARIANTS if k in res), flush=True)
    n, nl = len(rows), len(lines)
    found = [r for r in rows if r["found"]]
    out = [f"{n} photos of the same card, {nl} printed lines each; card found in {len(found)}/{n}", "",
           f"{'variant':12s} {'mean char err':>14s} {'lines exact':>12s}   (over the {len(found)} photos where the card was found)"]
    for k in VARIANTS:
        cer = np.mean([r[k][0] for r in found])
        ex = sum(r[k][1] for r in found)
        out.append(f"{k:12s} {100 * cer:13.1f}% {ex:6d}/{len(found) * nl}")
    print("\n" + "\n".join(out))
    (a.out / "summary.txt").write_text("\n".join(out) + "\n")
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1, default=float))
    while len(sheet) % 6:
        sheet.append(np.full_like(sheet[0], 255))
    cv2.imwrite(str(a.out / "detections.jpg"),
                np.vstack([np.hstack(sheet[i:i + 6]) for i in range(0, len(sheet), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return 0


if __name__ == "__main__":
    sys.exit(main())
