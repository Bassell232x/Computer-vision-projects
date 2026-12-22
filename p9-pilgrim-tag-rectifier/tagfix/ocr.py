"""Off-the-shelf OCR (Tesseract) and how well the printed fields were read.

Tesseract is optional: everything else works without it. Install it with
  Windows : the UB Mannheim installer (https://github.com/UB-Mannheim/tesseract/wiki), then
            `pip install pytesseract`; if it is not on PATH, set TESSERACT_CMD to tesseract.exe
  Ubuntu  : sudo apt install tesseract-ocr && pip install pytesseract
  macOS   : brew install tesseract && pip install pytesseract
"""
from __future__ import annotations

import os
import re

import cv2
import numpy as np

_OK = None


def available() -> bool:
    global _OK
    if _OK is None:
        try:
            import pytesseract
            if os.environ.get("TESSERACT_CMD"):
                pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
            pytesseract.get_tesseract_version()
            _OK = True
        except Exception:
            _OK = False
    return _OK


def read(img, psm=11, lang="eng"):
    """(text, mean word confidence 0-100) for a BGR image."""
    import pytesseract
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    d = pytesseract.image_to_data(rgb, lang=lang, config=f"--oem 1 --psm {psm}",
                                  output_type=pytesseract.Output.DICT)
    words = [(w, float(c)) for w, c in zip(d["text"], d["conf"]) if w.strip() and float(c) >= 0]
    if not words:
        return "", 0.0
    # rebuild the text line by line from the word boxes
    lines, key = {}, list(zip(d["block_num"], d["par_num"], d["line_num"]))
    for k, w, c in zip(key, d["text"], d["conf"]):
        if w.strip() and float(c) >= 0:
            lines.setdefault(k, []).append(w)
    text = "\n".join(" ".join(v) for _, v in sorted(lines.items()))
    return text, float(np.mean([c for _, c in words]))


def reading_score(text, conf):
    """How much confidently recognised text a reading holds: mean confidence x characters."""
    return conf * len(re.sub(r"[^A-Za-z0-9]", "", text))


def upright(img, psm=11, lang="eng"):
    """A rectified card can still be upside down. Read it both ways and keep the reading
    with more confidently recognised characters. Returns (image, angle, text, confidence)."""
    best = None
    for ang, im in ((0, img), (180, cv2.rotate(img, cv2.ROTATE_180))):
        text, conf = read(im, psm, lang)
        key = reading_score(text, conf)
        if best is None or key > best[0]:
            best = (key, im, ang, text, conf)
    return best[1:]


# ------------------------------------------------------------------ scoring

def _norm(s):
    s = s.upper().replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", s).strip()


def substring_distance(pattern, text):
    """Smallest edit distance between `pattern` and any substring of `text`
    (Sellers 1980: edit distance with a free start and end in the text)."""
    p, t = _norm(pattern), _norm(text)
    if not p:
        return 0
    prev = np.zeros(len(t) + 1, np.int32)                     # free start: row 0 is all zeros
    for i, pc in enumerate(p, 1):
        cur = np.empty_like(prev)
        cur[0] = i
        for j, tc in enumerate(t, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (pc != tc))
        prev = cur
    return int(prev.min())                                    # free end


def score_fields(fields: dict, text: str):
    """Per field: character error rate of its best match in the OCR text, and exact or not."""
    out = {}
    for k, v in fields.items():
        d = substring_distance(v, text)
        out[k] = {"cer": d / max(1, len(_norm(v))), "exact": d == 0}
    return out
