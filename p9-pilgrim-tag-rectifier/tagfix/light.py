"""ISP-style correction of a rectified card under harsh, uneven outdoor light.

Three problems, three stages:
  colour cast     -> white balance (gray world / white patch / the card's own paper)
  sun + shadow    -> illumination flattening: estimate the light falling on every
                     part of the card and divide it out, per colour channel, so a
                     blue-ish shadow and a warm sunlit half both end up neutral
  weak contrast   -> CLAHE on the lightness channel (contrast limited, tile by tile)

All functions take and return uint8 BGR images.
"""
from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------- white balance

def white_balance(img, method="paper"):
    """Global white balance: one gain per channel for the whole card.

    gray     : gray-world, the average colour is assumed to be grey
    white    : white-patch, the 99th percentile of each channel is assumed to be white
    paper    : the card's own background: bright, unsaturated pixels that are not
               clipped are averaged and made neutral (cards are mostly white/cream)
    """
    f = img.astype(np.float32)
    if method in (None, "none"):
        return img.copy()
    if method == "gray":
        ref = f.reshape(-1, 3).mean(axis=0)
    elif method == "white":
        ref = np.percentile(f.reshape(-1, 3), 99, axis=0)
    elif method == "paper":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, chroma = lab[..., 0], np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
        ok = (f.max(axis=2) < 250) & (chroma < np.percentile(chroma, 60))
        if ok.any():
            ok &= L >= np.percentile(L[ok], 70)
        ref = f[ok].mean(axis=0) if ok.sum() > 50 else np.percentile(f.reshape(-1, 3), 95, axis=0)
    else:
        raise ValueError(method)
    gains = ref.mean() / np.maximum(ref, 1.0)
    return cv2.convertScaleAbs(f * gains)


# ---------------------------------------------------------------- illumination

def illumination(img, text_px=None):
    """Per-channel estimate of the light falling on each part of the card.

    The card is mostly light paper with dark print, so the illumination is the
    *upper envelope* of the image: a grey closing (max then min filter) wider than
    any stroke removes the print, and a median removes what is left of it. Both keep
    a shadow's edge where it is. Only a light blur follows (sigma = k/12): a wider one
    smears the shadow edge, and dividing by a smeared edge leaves a bright/dark halo
    along it that breaks the words it crosses (fields read exactly on the development
    shadow/mixed photos: 59% with sigma = k/3, 82% k/6, 89% k/12, 86% with no blur)."""
    h, w = img.shape[:2]
    k = text_px or max(15, int(0.035 * w) | 1)          # ~3.5% of the card width: wider than a bold stroke
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    est = cv2.morphologyEx(img, cv2.MORPH_CLOSE, se)
    est = cv2.medianBlur(est, k if k <= 255 else 255)
    return cv2.GaussianBlur(est, (0, 0), k / 12)


def flatten(img, target=235, text_px=None):
    """Divide out the illumination, per channel: shadows and colour casts both go.

    Trade-off (the classic Retinex ambiguity): a large coloured area of the card
    (a header band) also looks like 'light', so it is pushed towards white too.
    That is fine for reading, so it is the 'readable' output; the 'natural' output
    keeps the colours (global white balance + CLAHE)."""
    est = illumination(img, text_px).astype(np.float32)
    out = img.astype(np.float32) * (target / np.maximum(est, 8.0))
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- contrast

def clahe(img, clip=2.0, tiles=8):
    """CLAHE on the L channel of Lab: local contrast, colours untouched."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    eq = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tiles), int(tiles)))
    lab[..., 0] = eq.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def binarize(img, block_frac=0.03, C=12):
    """Adaptive threshold (local mean) -> black print on white, for OCR."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = max(11, int(block_frac * img.shape[1]) | 1)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, b, C)
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------- presets

PRESETS = {
    # name: (white balance, flatten, clahe, binarize)
    "rectified": (None, False, None, False),
    "wb": ("paper", False, None, False),
    "gray_clahe": ("gray", False, 2.0, False),         # the brief's pipeline with gray-world WB
    "white_clahe": ("white", False, 2.0, False),       # ... with white-patch WB
    "wb_clahe": ("paper", False, 2.0, False),          # ... with the card's own paper as white
    "flat": (None, True, None, False),
    "flat_clahe": (None, True, 2.0, False),           # 'readable' output
    "flat_clahe_bin": (None, True, 2.0, True),
}


def enhance(card, preset="flat_clahe", clip=None, tiles=8, wb=None):
    """Apply one of PRESETS to a rectified card. `clip` / `wb` override the preset."""
    wbm, flat, cl, binz = PRESETS[preset]
    wbm = wb if wb is not None else wbm
    cl = clip if clip is not None and cl is not None else cl
    out = card
    if wbm:
        out = white_balance(out, wbm)
    if flat:
        out = flatten(out)
    if cl:
        out = clahe(out, cl, tiles)
    if binz:
        out = binarize(out)
    return out


def natural(card, clip=2.0):
    """Display output: colours kept (paper white balance + CLAHE)."""
    return clahe(white_balance(card, "paper"), clip)
