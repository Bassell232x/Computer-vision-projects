"""Is this video (or photo) real or a face swap? Frame-level scores, then a video-level verdict.

    python detect_video.py samples/videos/person901_deepfakes.mp4 --model samples/best_model_local.pt -o out
    python detect_video.py samples/videos --model samples/best_model_local.pt -o out          # a whole folder
    python detect_video.py my_clip.mp4 --every 5 --cam -o out                                 # + Grad-CAM picture

One run writes four files to the output folder, however many inputs there are:
  summary.txt   one line per input: verdict, mean P(fake), frames above 0.5, faces found
  frames.csv    every scored frame of every input (video, frame, face_found, p_fake)
  scored.mp4    all inputs one after another, each face boxed and labelled with P(fake), the verdict on top
  cam.jpg       with --cam: one tile per input, where the model looks on its most suspicious frame
--separate also writes one scored video (or photo) per input, in scored/.
The verdict is FAKE when the mean P(fake) over the frames is at least the threshold stored in the model (chosen on
the validation videos; change it with --threshold).

Trained on synthetic faces: the bundled model shows the pipeline working; for real videos train on
FaceForensics++ / Celeb-DF with the notebook first.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from fakeface.detect import FaceDetector, crop_face
from fakeface.engine import predict
from fakeface.explain import grad_cam, heat_overlay
from fakeface.models import Detector

VID = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def load_model(path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    net = Detector(ck["backbone"], pretrained=False)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    net.eval()
    return net, int(ck.get("size", 128)), float(ck.get("threshold", 0.5))


def frames_of(path: Path, every: int, max_frames: int):
    if path.suffix.lower() in IMG:
        im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        yield 0, im[:, :, ::-1].copy()
        return
    cap = cv2.VideoCapture(str(path))
    k = n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if k % every == 0:
            yield k, fr[:, :, ::-1].copy()
            n += 1
            if max_frames and n >= max_frames:
                break
        k += 1


def colour(p: float):
    return (220, 60, 61) if p >= 0.5 else (10, 172, 35)


def text(img, s, org, scale, rgb, thick):
    """A label on a dark box, readable on any background."""
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 1), (20, 20, 20), -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, rgb, thick, cv2.LINE_AA)


def fit(img, w, h):
    """Letterbox an RGB frame into w x h (keeps the aspect ratio)."""
    ih, iw = img.shape[:2]
    k = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * k)), max(1, round(ih * k))
    canvas = np.zeros((h, w, 3), np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def cam_sheet(tiles, cols=2):
    """tiles: (name, verdict, mean, crop+heat picture) -> one RGB contact sheet."""
    th, tw = 150, 256
    cells = []
    for name, verdict, mean, pic in tiles:
        cell = np.full((th + 26, tw, 3), 255, np.uint8)
        cell[26:] = cv2.resize(pic, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(cell, f"{name[:22]}  {verdict} {mean:.2f}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (220, 60, 61) if verdict == "FAKE" else (10, 140, 35), 1, cv2.LINE_AA)
        cells.append(cell)
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 255))
    rows = [np.hstack([np.pad(c, ((3, 3), (3, 3), (0, 0)), constant_values=255) for c in cells[i:i + cols]])
            for i in range(0, len(cells), cols)]
    return np.vstack(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--model", default="samples/best_model_local.pt")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--every", type=int, default=1, help="score every N-th frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="mean P(fake) for a FAKE verdict (default: the one stored in the model, chosen on validation)")
    ap.add_argument("--cam", action="store_true", help="save a Grad-CAM picture of the most suspicious frame")
    ap.add_argument("--separate", action="store_true", help="also write one scored video/photo per input in scored/")
    a = ap.parse_args(argv)
    net, size, thr_model = load_model(a.model)
    if a.threshold is None:
        a.threshold = thr_model
    det = FaceDetector()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for s in a.inputs:
        p = Path(s)
        files += sorted(q for q in p.iterdir() if q.suffix.lower() in VID | IMG) if p.is_dir() else [p]
    summary, all_rows, tiles = [], [], []
    writer, size_wh = None, None
    for f in files:
        rows, vis_frames, crops = [], [], []
        for k, fr in frames_of(f, a.every, a.max_frames):
            faces = det.detect(fr)
            vis = fr.copy()
            if faces:
                box = faces[0]
                c = cv2.resize(crop_face(fr, box, 160), (size, size), interpolation=cv2.INTER_AREA)
                p = float(predict(net, c[None])[0])
                crops.append((p, c))
                x0, y0, x1, y1 = box[:4]
                cv2.rectangle(vis, (x0, y0), (x1, y1), colour(p), 2)
                ly = y0 - 8 if y0 - 8 >= 48 else min(y1 + 20, vis.shape[0] - 6)   # keep clear of the verdict
                text(vis, f"fake {p:.2f}", (x0, ly), 0.5, (255, 255, 255), 1)
            rows.append({"video": f.name, "frame": k, "face_found": int(bool(faces)),
                         "p_fake": round(p, 4) if faces else ""})
            vis_frames.append(vis)
        ps = np.array([r["p_fake"] for r in rows if r["p_fake"] != ""], float)
        if len(ps) == 0:
            line = f"{f.name}: no face found"
            print(line)
            summary.append(line)
            all_rows += rows
            continue
        mean = float(ps.mean())
        verdict = "FAKE" if mean >= a.threshold else "REAL"
        all_rows += rows
        for v in vis_frames:
            text(v, f"{verdict}  mean P(fake) {mean:.2f}", (8, 22), 0.6, colour(1.0 if verdict == "FAKE" else 0.0), 2)
        still = f.suffix.lower() in IMG
        if writer is None:
            h, w = vis_frames[0].shape[:2]
            size_wh = (w + w % 2, h + h % 2)
            writer = cv2.VideoWriter(str(out / "scored.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12, size_wh)
        for v in (vis_frames * 12 if still else vis_frames):          # a photo stays on screen for 1 s
            labelled = fit(v, *size_wh)
            text(labelled, f.name, (8, size_wh[1] - 10), 0.45, (255, 255, 255), 1)
            writer.write(labelled[:, :, ::-1])
        if a.separate:
            sep = out / "scored"
            sep.mkdir(exist_ok=True)
            if still:
                cv2.imwrite(str(sep / f"{f.stem}_scored.jpg"), vis_frames[0][:, :, ::-1])
            else:
                h, w = vis_frames[0].shape[:2]
                vw = cv2.VideoWriter(str(sep / f"{f.stem}_scored.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12, (w, h))
                for v in vis_frames:
                    vw.write(v[:, :, ::-1])
                vw.release()
        if a.cam:
            p, c = max(crops, key=lambda t: t[0])
            cam = grad_cam(net, c)
            tiles.append((f.stem, verdict, mean, np.hstack([cv2.resize(c, (256, 256)),
                                                             cv2.resize(heat_overlay(c, cam), (256, 256))])))
        line = (f"{f.name}: {verdict} (mean P(fake) {mean:.2f}, threshold {a.threshold:.2f}, "
                f"{int((ps >= 0.5).sum())}/{len(ps)} frames above 0.5, "
                f"faces found in {sum(r['face_found'] for r in rows)}/{len(rows)} frames)")
        print(line)
        summary.append(line)
    if writer is not None:
        writer.release()
    if all_rows:
        with (out / "frames.csv").open("w", newline="") as fh:
            wr = csv.DictWriter(fh, list(all_rows[0].keys()))
            wr.writeheader()
            wr.writerows(all_rows)
    if tiles:
        cv2.imwrite(str(out / "cam.jpg"), cam_sheet(tiles)[:, :, ::-1])
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    made = ["summary.txt"] + (["frames.csv"] if all_rows else []) + (["scored.mp4"] if writer is not None else []) \
        + (["cam.jpg"] if tiles else []) + (["scored/"] if a.separate else [])
    print(f"-> {out}/ ({', '.join(made)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
