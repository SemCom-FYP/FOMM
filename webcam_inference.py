# coding: utf-8
"""
Real-time First Order Motion Model (FOMM) webcam demo.

Shows three panels side-by-side:
  [Webcam / driving]  |  [Source portrait]  |  [Animated result]

Setup (one-time):
    pip install torch torchvision opencv-python numpy pyyaml scipy
    Download a pre-trained checkpoint (e.g. vox-cpk.pth.tar) from one of:
      google-drive: https://drive.google.com/open?id=1PyQJmkdCsAkOYwUyaj_l-l0as-iLDgeH
      yandex-disk:  https://yadi.sk/d/lEw8uRm140L_eQ
    Place it in this folder (or pass --checkpoint path/to/file.pth.tar).

Usage:
    python webcam_inference.py --source path/to/face.jpg
    python webcam_inference.py --source path/to/face.jpg --config config/vox-256.yaml --checkpoint vox-cpk.pth.tar
    python webcam_inference.py --source path/to/face.jpg --camera 1 --cpu

Keyboard shortcuts while running:
    q / ESC  — quit
    r        — reset the reference driving frame (re-calibrate to current webcam pose)

Performance tips:
    --det_interval 5     Re-run face detection every N frames; reuse last box between (default: 1)
    --no_crop_driving     Skip face detection; use a center-square crop of the webcam frame
    --decode_every 2      Run the generator only every N frames; show previous result otherwise
    --cpu                 Force CPU inference (slow; use only without a CUDA GPU)
"""

import sys
import os
import argparse
import time
import threading

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.generator import OcclusionAwareGenerator
from modules.keypoint_detector import KPDetector
from sync_batchnorm import DataParallelWithCallback


# ──────────────────────────────────────────────────────────────────────────────
# Model loading & keypoint normalization — reimplemented from demo.py/animate.py
# directly (rather than importing those modules) so this script stays lean and
# doesn't pull in their unrelated video/plotting dependencies (imageio, ffmpeg,
# matplotlib, pandas).
# ──────────────────────────────────────────────────────────────────────────────

def load_checkpoints(config_path, checkpoint_path, cpu=False):
    with open(config_path) as f:
        config = yaml.full_load(f)

    generator = OcclusionAwareGenerator(**config["model_params"]["generator_params"],
                                        **config["model_params"]["common_params"])
    kp_detector = KPDetector(**config["model_params"]["kp_detector_params"],
                             **config["model_params"]["common_params"])
    if not cpu:
        generator.cuda()
        kp_detector.cuda()

    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu") if cpu else None)
    generator.load_state_dict(checkpoint["generator"])
    kp_detector.load_state_dict(checkpoint["kp_detector"])

    if not cpu:
        generator = DataParallelWithCallback(generator)
        kp_detector = DataParallelWithCallback(kp_detector)

    generator.eval()
    kp_detector.eval()
    return generator, kp_detector


def normalize_kp(kp_source, kp_driving, kp_driving_initial, adapt_movement_scale=False,
                 use_relative_movement=False, use_relative_jacobian=False):
    if adapt_movement_scale:
        source_area = ConvexHull(kp_source["value"][0].data.cpu().numpy()).volume
        driving_area = ConvexHull(kp_driving_initial["value"][0].data.cpu().numpy()).volume
        scale = np.sqrt(source_area) / np.sqrt(driving_area)
    else:
        scale = 1

    kp_new = {k: v for k, v in kp_driving.items()}
    if use_relative_movement:
        kp_value_diff = (kp_driving["value"] - kp_driving_initial["value"]) * scale
        kp_new["value"] = kp_value_diff + kp_source["value"]

        if use_relative_jacobian:
            jacobian_diff = torch.matmul(kp_driving["jacobian"], torch.inverse(kp_driving_initial["jacobian"]))
            kp_new["jacobian"] = torch.matmul(jacobian_diff, kp_source["jacobian"])

    return kp_new


# ──────────────────────────────────────────────────────────────────────────────
# Threaded camera reader — keeps the latest frame in a slot so inference
# never blocks waiting for cap.read().
# ──────────────────────────────────────────────────────────────────────────────

class CameraReader:
    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self):
        self._running = False
        self._cap.release()


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def draw_label(img, text, pos=(8, 22), color=(0, 255, 80)):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


DISPLAY_SIZE = 512


def make_display(driving_bgr, source_bgr, result_bgr, fps=None):
    panels = [cv2.resize(p, (DISPLAY_SIZE, DISPLAY_SIZE)) for p in
              (driving_bgr, source_bgr, result_bgr)]
    labels = ["Webcam (driving)", "Source portrait", "Animated result"]
    for panel, label in zip(panels, labels):
        draw_label(panel, label)
    row = np.hstack(panels)
    if fps is not None:
        cv2.putText(row, f"FPS: {fps:.1f}", (row.shape[1] - 110, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)
    return row


def frame_to_tensor(img_rgb_uint8: np.ndarray, cpu: bool) -> torch.Tensor:
    """uint8 HxWx3 RGB -> float32 NCHW tensor in [0, 1], matching FOMM's training preprocessing."""
    t = torch.tensor(img_rgb_uint8[np.newaxis].astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    return t if cpu else t.cuda()


def tensor_to_bgr(prediction: torch.Tensor) -> np.ndarray:
    """NCHW float tensor in [0, 1] (generator output) -> uint8 HxWx3 BGR for display."""
    img = prediction[0].permute(1, 2, 0).data.cpu().numpy()
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


# ──────────────────────────────────────────────────────────────────────────────
# Cheap face cropper — Haar cascade (no extra dependency) with box smoothing,
# since FOMM itself ships no face detector (its own demo expects pre-cropped
# 256x256 source/driving frames).
# ──────────────────────────────────────────────────────────────────────────────

class FaceCropper:
    def __init__(self, margin: float = 0.4, smoothing: float = 0.4):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector = cv2.CascadeClassifier(cascade_path)
        self._margin = margin
        self._smoothing = smoothing
        self._box = None  # (x0, y0, side), smoothed

    def detect(self, frame_bgr: np.ndarray):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            return False
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        box = self._square_box(x, y, w, h, frame_bgr.shape)
        self._update(box)
        return True

    def _square_box(self, x, y, w, h, shape):
        H, W = shape[:2]
        side = int(max(w, h) * (1 + self._margin))
        side = min(side, W, H)
        cx, cy = x + w / 2, y + h / 2
        x0 = int(min(max(cx - side / 2, 0), W - side))
        y0 = int(min(max(cy - side / 2, 0), H - side))
        return x0, y0, side

    def _update(self, box):
        if self._box is None:
            self._box = box
            return
        a = self._smoothing
        bx, by, bs = self._box
        x, y, s = box
        self._box = (int(a * x + (1 - a) * bx), int(a * y + (1 - a) * by), int(a * s + (1 - a) * bs))

    def crop(self, frame_bgr: np.ndarray):
        if self._box is None:
            return None
        x0, y0, side = self._box
        return frame_bgr[y0:y0 + side, x0:x0 + side]

    def reset(self):
        self._box = None

    @property
    def has_box(self) -> bool:
        return self._box is not None


def center_square_crop(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return frame_bgr[y0:y0 + side, x0:x0 + side]


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="First Order Motion Model real-time webcam demo")
    parser.add_argument("--source", "-s", required=True,
                        help="Path to source portrait image (JPG/PNG)")
    parser.add_argument("--config", default="config/vox-256.yaml",
                        help="Path to the FOMM model config (default: config/vox-256.yaml)")
    parser.add_argument("--checkpoint", default="vox-cpk.pth.tar",
                        help="Path to the pre-trained checkpoint (default: vox-cpk.pth.tar)")
    parser.add_argument("--camera", "-c", type=int, default=0,
                        help="OpenCV camera device index (default: 0)")
    parser.add_argument("--width",  type=int, default=640, help="Camera capture width")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--absolute", action="store_true",
                        help="Use absolute keypoint coordinates instead of relative motion "
                             "(relative is almost always what you want for a live demo)")
    parser.add_argument("--no_adapt_scale", action="store_true",
                        help="Disable movement-scale adaptation between source/driving convex hulls")
    parser.add_argument("--no_crop_driving", action="store_true",
                        help="Skip face detection; use a center-square crop of the webcam frame")
    parser.add_argument("--det_interval", type=int, default=1,
                        help="Re-run Haar face detection every N frames; reuse the last box "
                             "between detections (default: 1 — every frame)")
    parser.add_argument("--decode_every", type=int, default=1,
                        help="Run the generator only every N frames; show previous result on "
                             "skipped frames (default: 1 — every frame)")
    parser.add_argument("--profile", action="store_true",
                        help="Print per-step timing every 30 frames to identify the bottleneck")
    args = parser.parse_args()

    if not args.cpu and not torch.cuda.is_available():
        print("No CUDA GPU detected — falling back to --cpu (will be slow).")
        args.cpu = True

    relative = not args.absolute
    adapt_scale = not args.no_adapt_scale

    # ── Load models ───────────────────────────────────────────────────────────
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: checkpoint not found: {args.checkpoint}\n"
              "Download a pre-trained checkpoint (see this script's docstring) and pass "
              "--checkpoint path/to/file.pth.tar")
        sys.exit(1)

    print("Loading First Order Model …")
    generator, kp_detector = load_checkpoints(
        config_path=args.config, checkpoint_path=args.checkpoint, cpu=args.cpu,
    )

    # ── Load & pre-process source image (done once) ───────────────────────────
    print(f"Loading source image: {args.source}")
    if not os.path.exists(args.source):
        print(f"ERROR: source file not found: {args.source}")
        sys.exit(1)

    source_bgr_raw = cv2.imread(args.source)
    if source_bgr_raw is None:
        print("ERROR: Could not read source image.")
        sys.exit(1)

    source_bgr_raw = center_square_crop(source_bgr_raw)
    source_rgb_256 = cv2.cvtColor(cv2.resize(source_bgr_raw, (256, 256), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB)
    source_bgr_256 = cv2.cvtColor(source_rgb_256, cv2.COLOR_RGB2BGR)

    source_tensor = frame_to_tensor(source_rgb_256, cpu=args.cpu)
    with torch.no_grad():
        kp_source = kp_detector(source_tensor)

    # ── Open webcam ───────────────────────────────────────────────────────────
    print(f"Opening camera {args.camera} …")
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        sys.exit(1)

    cam = CameraReader(cap)
    cropper = FaceCropper()

    print("Running!  Press  q / ESC  to quit,  r  to reset reference frame.")
    cv2.namedWindow("FOMM Realtime", cv2.WINDOW_NORMAL)

    kp_driving_initial = None

    blank = np.zeros((DISPLAY_SIZE, DISPLAY_SIZE, 3), dtype=np.uint8)
    draw_label(blank, "waiting…", color=(100, 100, 100))

    fps_acc   = 0.0
    fps_alpha = 0.1
    t_prev    = time.perf_counter()

    det_counter  = 0
    frame_count  = 0
    result_bgr   = np.zeros((256, 256, 3), dtype=np.uint8)  # placeholder until first decode

    while True:
        t_frame_start = time.perf_counter()
        ret, frame_bgr = cam.read()
        frame_count += 1
        if not ret or frame_bgr is None:
            time.sleep(0.001)
            continue

        # ── Driving face crop ─────────────────────────────────────────────────
        if args.no_crop_driving:
            driving_bgr_256 = cv2.resize(center_square_crop(frame_bgr), (256, 256))
        else:
            if det_counter >= args.det_interval or not cropper.has_box:
                found = cropper.detect(frame_bgr)
                det_counter = 0
                if not found and not cropper.has_box:
                    cam_panel = cv2.resize(center_square_crop(frame_bgr), (256, 256))
                    draw_label(cam_panel, "No face detected", color=(0, 0, 220))
                    cv2.imshow("FOMM Realtime", make_display(cam_panel, source_bgr_256, blank))
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                    continue
            det_counter += 1
            face_crop = cropper.crop(frame_bgr)
            driving_bgr_256 = cv2.resize(face_crop, (256, 256))

        driving_rgb_256 = cv2.cvtColor(driving_bgr_256, cv2.COLOR_BGR2RGB)

        # ── Extract driving keypoints & animate ───────────────────────────────
        _t0 = time.perf_counter()
        driving_tensor = frame_to_tensor(driving_rgb_256, cpu=args.cpu)
        with torch.no_grad():
            kp_driving = kp_detector(driving_tensor)

            if kp_driving_initial is None:
                kp_driving_initial = {k: v.clone() for k, v in kp_driving.items()}
                print("Reference frame set.")

            kp_norm = normalize_kp(
                kp_source=kp_source, kp_driving=kp_driving,
                kp_driving_initial=kp_driving_initial,
                use_relative_movement=relative,
                use_relative_jacobian=relative,
                adapt_movement_scale=adapt_scale,
            )
            _t1 = time.perf_counter()

            if frame_count % args.decode_every == 0:
                out = generator(source_tensor, kp_source=kp_source, kp_driving=kp_norm)
                result_bgr = tensor_to_bgr(out["prediction"])
            # else: reuse result_bgr from previous decoded frame
        _t2 = time.perf_counter()

        # ── FPS ───────────────────────────────────────────────────────────────
        t_now    = time.perf_counter()
        inst_fps = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev   = t_now
        fps_acc  = fps_alpha * inst_fps + (1 - fps_alpha) * fps_acc if fps_acc > 0 else inst_fps

        if args.profile and frame_count % 30 == 1:
            crop_ms   = (_t0 - t_frame_start) * 1000
            motion_ms = (_t1 - _t0) * 1000
            decode_ms = (_t2 - _t1) * 1000
            total_ms  = (_t2 - t_frame_start) * 1000
            print(f"[profile] crop={crop_ms:5.1f}ms  motion={motion_ms:5.1f}ms  "
                  f"decode={decode_ms:5.1f}ms  total={total_ms:5.1f}ms")

        # ── Display ───────────────────────────────────────────────────────────
        display = make_display(driving_bgr_256, source_bgr_256, result_bgr, fps=fps_acc)
        cv2.imshow("FOMM Realtime", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            kp_driving_initial = None
            cropper.reset()
            det_counter = 0
            print("Reference frame cleared — will re-calibrate on next face detection.")

    cam.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
