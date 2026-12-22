"""Photo -> flat, evenly lit, readable card."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import ocr
from .detect import Detection, detect_card
from .geometry import KINDS, estimate_aspect, order_corners, pick_kind, rectify
from .light import enhance, natural


@dataclass
class Result:
    detection: Detection
    quad: np.ndarray             # TL TR BR BL with the card's long side on top
    aspect: float                # real width / height used for the flat card
    kind: str | None             # 'id', 'tag' or None (other shape)
    card: np.ndarray             # rectified, no light correction
    natural: np.ndarray          # colours kept: paper white balance + CLAHE
    readable: np.ndarray         # illumination flattened + CLAHE (shadows and casts gone)
    rotated: int = 0             # 0 or 180 after the OCR upright check
    text: str = ""
    ocr_conf: float = 0.0
    read_from: str = ""          # which image the kept OCR reading came from
    timings: dict = field(default_factory=dict)


def landscape(quad, image_shape):
    """Reorder the corners so that the card's long side is the top edge."""
    q = order_corners(quad)
    asp, _ = estimate_aspect(q, image_shape)
    if asp < 1:
        q = np.roll(q, -1, axis=0)
        asp, _ = estimate_aspect(q, image_shape)
    return q, asp


def process(img, kind="auto", corners=None, width=1000, read_text=False, any_shape=False) -> Result:
    """kind: 'auto' (ID-1 or tag from the estimated shape), 'id', 'tag', or 'any' (keep the estimate).
    corners: optional 4 (x, y) points to skip detection (manual fallback)."""
    import time
    t = {}
    t0 = time.perf_counter()
    if corners is not None:
        det = Detection(order_corners(corners), True, 1.0, method="manual")
    else:
        det = detect_card(img, any_shape=any_shape or kind == "any")
    t["detect"] = time.perf_counter() - t0
    q, asp = landscape(det.quad, img.shape)
    k = None
    if kind in KINDS:
        k = kind
    elif kind == "auto":
        k = pick_kind(asp)
    if k:
        asp = KINDS[k][0] / KINDS[k][1]
    t0 = time.perf_counter()
    card, _ = rectify(img, q, asp, width)
    nat = natural(card)
    rd = enhance(card, "flat_clahe")
    t["rectify+light"] = time.perf_counter() - t0
    res = Result(det, q, asp, k, card, nat, rd, timings=t)
    if read_text and ocr.available():
        t0 = time.perf_counter()
        img_up, ang, text, conf = ocr.upright(rd)
        if ang == 180:
            res.card, res.natural, res.readable = (cv2.rotate(x, cv2.ROTATE_180) for x in (card, nat, rd))
            res.quad = np.roll(q, 2, axis=0)
        res.rotated, res.text, res.ocr_conf, res.read_from = ang, text, conf, "readable"
        # Flattening wins big under uneven light but can cost a little on an evenly lit, worn
        # card (it lifts grain and dirt). Read the plain rectified card too and keep whichever
        # reading Tesseract is more confident about (confidence x characters read).
        t2, c2 = ocr.read(res.card)
        if ocr.reading_score(t2, c2) > ocr.reading_score(text, conf):
            res.text, res.ocr_conf, res.read_from = t2, c2, "rectified"
        t["ocr"] = time.perf_counter() - t0
    return res
