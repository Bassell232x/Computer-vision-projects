"""Corner ordering, the card's true aspect ratio from one photo, and rectification.

A card photographed at an angle is a quadrilateral. Its four corners fix the
homography to a flat rectangle, but not that rectangle's shape: the same quad can
come from a square seen at a slant or from a long tag seen straight on. If the
camera is a pinhole with square pixels and the principal point at the image
centre, the quad's vanishing geometry pins down the focal length and with it the
real width/height ratio (Zhang & He, "Whiteboard scanning and image
enhancement", 2007). That lets the tool tell an ID-1 card (85.6 x 54 mm) from a
luggage tag of another shape without being told.
"""
from __future__ import annotations

import cv2
import numpy as np

# real card / tag sizes in mm (width x height, landscape)
KINDS = {
    "id": (85.6, 54.0),    # ISO/IEC 7810 ID-1: national IDs, Nusuk / pilgrim cards, bank cards
    "tag": (110.0, 64.0),  # a common airline / group luggage-tag size
}


def order_corners(pts) -> np.ndarray:
    """4 points -> top-left, top-right, bottom-right, bottom-left (image coordinates)."""
    p = np.asarray(pts, np.float64).reshape(4, 2)
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]                      # clockwise in image coordinates (y down)
    k = int(np.argmin(p.sum(axis=1)))           # top-left = smallest x + y
    return np.roll(p, -k, axis=0)


def side_lengths(q):
    q = order_corners(q)
    return np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)   # top, right, bottom, left


def estimate_aspect(q, image_shape):
    """Real width/height of the rectangle seen as quad `q` (Zhang & He 2007). `q` must be in
    TL, TR, BR, BL order; the 'width' is the TL-TR side, so rolling the corners by one
    gives the reciprocal.

    Returns (aspect, focal_px). focal_px is None when the quad is too close to a
    parallelogram for the focal length to be observable; the aspect then comes
    from the mean side lengths, which is exact for a fronto-parallel view."""
    h, w = image_shape[:2]
    u0, v0 = w / 2.0, h / 2.0
    q = np.asarray(q, np.float64).reshape(4, 2)       # used in the order given: TL TR BR BL of the
    tl, tr, br, bl = q                                # rectangle as it will be flattened
    # paper's labelling: m1 = (0,0), m2 = (w,0), m3 = (0,h), m4 = (w,h)
    m1, m2, m3, m4 = (np.r_[p, 1.0] for p in (tl, tr, bl, br))
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    s = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)   # top, right, bottom, left
    simple = (s[0] + s[2]) / (s[1] + s[3])
    if abs(n2[2]) < 1e-6 or abs(n3[2]) < 1e-6:
        return float(simple), None
    f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0)
           + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)) / (n2[2] * n3[2])
    if not np.isfinite(f2) or f2 <= (0.3 * max(h, w)) ** 2 or f2 >= (20 * max(h, w)) ** 2:
        return float(simple), None              # nearly affine view: focal not observable
    f = np.sqrt(f2)
    Ainv = np.linalg.inv(np.array([[f, 0, u0], [0, f, v0], [0, 0, 1.0]]))
    a2, a3 = Ainv @ n2, Ainv @ n3
    return float(np.sqrt((a2 @ a2) / (a3 @ a3))), float(f)


def pick_kind(aspect, tol=0.10):
    """Nearest known card shape if the estimate is within `tol` (relative), else None."""
    best = min(KINDS, key=lambda k: abs(aspect - KINDS[k][0] / KINDS[k][1]))
    ref = KINDS[best][0] / KINDS[best][1]
    return best if abs(aspect - ref) / ref <= tol else None


def rectify(img, quad, aspect, width=1000):
    """Warp the quad (TL, TR, BR, BL, used in the order given: TL-TR becomes the top edge)
    to a flat width x (width / aspect) image (cubic interpolation)."""
    W, H = int(width), int(round(width / aspect))
    src = np.asarray(quad, np.float32).reshape(4, 2)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), M


def corner_error(q_est, q_true):
    """Largest corner distance (px), allowing for the same quad with corners in another start position."""
    a, b = order_corners(q_est), order_corners(q_true)
    return float(min(np.linalg.norm(np.roll(a, k, axis=0) - b, axis=1).max() for k in range(4)))
