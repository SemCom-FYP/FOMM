# coding: utf-8
"""
First Order Motion Model as a conferencing video codec.

Sender side (`MotionEncoder`) crops the face out of the webcam frame, runs only
FOMM's keypoint detector on it and emits the result: 10 keypoint positions and
their 2x2 Jacobians — 60 numbers, 120 bytes quantised.

Receiver side (`AvatarRenderer`) holds the peer's source portrait and its
keypoints, computed once. Each arriving keypoint set is composed against that
with FOMM's *relative* motion rule, then the generator warps the portrait into a
256x256 frame:

    value_new    = (value_driving - value_initial) * scale + value_source
    jacobian_new = jacobian_driving @ inv(jacobian_initial) @ jacobian_source

`initial` is the peer's neutral frame, established by the first packet of a
stream or by any packet carrying FLAG_CALIBRATE, and `scale` adapts the motion
to the portrait's face size (the ratio of the two keypoint convex hulls). Sender
and receiver therefore agree on nothing beyond the packets themselves.

FOMM ships no face detector, so the crop box comes from InsightFace (detection
plus 106-point landmark tracking between detections) when the `insightface`
package is installed. Without it, a Haar cascade (bundled with OpenCV) is the
fallback.
"""

import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch
import yaml

FOMM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FOMM_ROOT not in sys.path:
    sys.path.insert(0, FOMM_ROOT)

from modules.generator import OcclusionAwareGenerator       # noqa: E402
from modules.keypoint_detector import KPDetector             # noqa: E402

log = logging.getLogger("fomm_codec")

RENDER_SIZE = 256

# Crop framing, as fractions of the detected face box (which runs from about the
# forehead to the chin). The crop is (1 + FACE_MARGIN) face boxes wide and its
# centre sits FACE_LIFT above the face's, leaving room for hair and the top of the
# head. Portrait and webcam share these: FOMM expects both framed alike.
FACE_MARGIN = 1.0
FACE_LIFT = 0.15
DEFAULT_CONFIG = os.path.join(FOMM_ROOT, "config", "vox-256.yaml")


def default_checkpoint() -> str:
    """vox-adv-cpk is the sharper of the two shipped checkpoints."""
    for name in ("vox-adv-cpk.pth", "vox-adv-cpk.pth.tar", "vox-cpk.pth", "vox-cpk.pth.tar"):
        path = os.path.join(FOMM_ROOT, "checkpoints", name)
        if os.path.exists(path):
            return path
    return os.path.join(FOMM_ROOT, "checkpoints", "vox-cpk.pth")


@dataclass
class MotionState:
    """The per-frame quantities that actually travel over the wire."""
    value: np.ndarray           # (10, 2)
    jacobian: np.ndarray        # (10, 2, 2)


class FommEngine:
    """Owns the generator and keypoint detector once per process; encoders and
    renderers share it. Calls are serialised behind one lock: a single GPU
    rendering N peers is better off round-robining than thrashing contexts."""

    def __init__(self, config_path: Optional[str] = None, checkpoint_path: Optional[str] = None,
                 force_cpu: bool = False):
        config_path = config_path or DEFAULT_CONFIG
        checkpoint_path = checkpoint_path or default_checkpoint()
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"FOMM checkpoint not found: {checkpoint_path} (pass --checkpoint)")
        with open(config_path) as f:
            config = yaml.full_load(f)
        params = config["model_params"]

        self.force_cpu = force_cpu
        self.device = torch.device(
            "cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
        # Off although every shape here is fixed: cuDNN repeats its tuning on each
        # new thread (~16 s to build a portrait, ~25 s for a first frame, measured)
        # for no faster rendering afterwards.
        torch.backends.cudnn.benchmark = False

        self.generator = OcclusionAwareGenerator(**params["generator_params"],
                                                 **params["common_params"])
        self.kp_detector = KPDetector(**params["kp_detector_params"],
                                      **params["common_params"])
        checkpoint = _load_checkpoint(checkpoint_path)
        self.generator.load_state_dict(checkpoint["generator"])
        self.kp_detector.load_state_dict(checkpoint["kp_detector"])
        # eval() batch-norm needs none of FOMM's multi-GPU sync wrappers.
        self.generator.to(self.device).eval()
        self.kp_detector.to(self.device).eval()
        self.lock = threading.RLock()
        # Loaded here so --cpu reaches it before load_avatar_rgb needs it.
        get_face_analysis(force_cpu=force_cpu)

    def to_tensor(self, rgb_uint8: np.ndarray) -> torch.Tensor:
        """uint8 HxWx3 RGB -> float32 1x3xHxW in [0, 1], FOMM's training input."""
        t = torch.from_numpy(rgb_uint8.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        return t.to(self.device)


def _load_checkpoint(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                               # torch < 1.13: no weights_only
        return torch.load(path, map_location="cpu")


# ── face finding ─────────────────────────────────────────────────────────────

def _square_box(cx: float, cy: float, side: float, shape) -> tuple:
    """(x0, y0, side) of a square centred on (cx, cy), kept inside the frame."""
    H, W = shape[:2]
    side = int(min(side, W, H))
    return (int(min(max(cx - side / 2, 0), W - side)),
            int(min(max(cy - side / 2, 0), H - side)), side)


class _BoxCropper:
    """Shared box bookkeeping: framing, smoothing, cropping, reset."""

    def __init__(self, margin: float = FACE_MARGIN, smoothing: float = 0.4,
                 lift: float = FACE_LIFT):
        self.margin = margin
        self.lift = lift
        self.smoothing = smoothing
        self.box: Optional[tuple] = None            # (x0, y0, side)

    def _frame_face(self, cx: float, cy: float, size: float, shape) -> None:
        """Move the crop towards a face centred on (cx, cy), `size` across."""
        self._update(_square_box(cx, cy - self.lift * size,
                                 size * (1 + self.margin), shape))

    def _update(self, box: tuple) -> None:
        if self.box is None:
            self.box = box
        else:
            a = self.smoothing
            self.box = tuple(int(a * n + (1 - a) * o) for n, o in zip(box, self.box))

    def crop(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self.box is None:
            return None
        x0, y0, side = self.box
        return frame_bgr[y0:y0 + side, x0:x0 + side]

    def reset(self):
        self.box = None


class FaceCropper(_BoxCropper):
    """Haar-cascade face box, smoothed, expanded to a square with a margin.
    The fallback when InsightFace is not available."""

    def __init__(self, margin: float = FACE_MARGIN, smoothing: float = 0.4,
                 lift: float = FACE_LIFT):
        super().__init__(margin, smoothing, lift)
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector = cv2.CascadeClassifier(path)
        if self._detector.empty():
            raise RuntimeError(f"cannot load the Haar cascade at {path}")

    def detect(self, frame_bgr: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                                minSize=(80, 80))
        if len(faces) == 0:
            return False
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        self._frame_face(x + w / 2, y + h / 2, max(w, h), frame_bgr.shape)
        return True

    def track(self, frame_bgr: np.ndarray) -> bool:
        # Haar has no cheap tracking mode; a detection is already cheap.
        return self.detect(frame_bgr)


# ── InsightFace face tracking ────────────────────────────────────────────────

# The landmark extent (brows to chin, cheek to cheek) is a little tighter than the
# box a Haar cascade returns, so this keeps `margin` framing the face about as it
# did before. Avatar and webcam go through the same cropper, so what matters most
# is that the two match each other.
LANDMARK_TO_HAAR = 1.15

_if_lock = threading.Lock()
_if_state: dict = {}            # "app", or "error"


def get_face_analysis(force_cpu: bool = False):
    """InsightFace's detector + 106-point landmark model, loaded once per process
    (weights are fetched to ~/.insightface on first use). None when `insightface`
    or `onnxruntime` is not installed or the load fails."""
    with _if_lock:
        if not _if_state:
            try:
                import onnxruntime
                from insightface.app import FaceAnalysis
                use_gpu = (not force_cpu and torch.cuda.is_available()
                           and "CUDAExecutionProvider" in onnxruntime.get_available_providers())
                app = FaceAnalysis(
                    name="buffalo_l", allowed_modules=["detection", "landmark_2d_106"],
                    providers=["CUDAExecutionProvider" if use_gpu else "CPUExecutionProvider"])
                app.prepare(ctx_id=0 if use_gpu else -1, det_size=(512, 512), det_thresh=0.1)
                _if_state["app"] = app
            except Exception as exc:
                _if_state["error"] = f"{type(exc).__name__}: {exc}"
                log.warning("InsightFace face tracking unavailable (%s); falling back "
                            "to the Haar cascade (pip install insightface onnxruntime)",
                            _if_state["error"])
        return _if_state.get("app")


class LandmarkCropper(_BoxCropper):
    """Square crop box from InsightFace: the detector finds the face every
    `det_interval` frames and the 106-point landmark model follows it frame to
    frame in between, boxed from the previous frame's landmarks."""

    def __init__(self, app, lock=None, margin: float = FACE_MARGIN,
                 smoothing: float = 0.4, lift: float = FACE_LIFT):
        super().__init__(margin, smoothing, lift)
        self._app = app
        self._landmarker = app.models["landmark_2d_106"]
        self._lock = lock or threading.RLock()
        self._lmk: Optional[np.ndarray] = None

    def reset(self):
        super().reset()
        self._lmk = None

    def _accept(self, lmk: np.ndarray, shape) -> bool:
        self._lmk = lmk
        lo, hi = lmk.min(axis=0), lmk.max(axis=0)
        cx, cy = (lo + hi) / 2
        size = float((hi - lo).max()) * LANDMARK_TO_HAAR
        self._frame_face(cx, cy, size, shape)
        return True

    def detect(self, frame_bgr: np.ndarray) -> bool:
        try:
            with self._lock:
                faces = self._app.get(frame_bgr)
        except Exception as exc:
            log.debug("face detection failed: %s", exc)
            faces = []
        if not faces:
            self._lmk = None
            return False
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return self._accept(np.asarray(face.landmark_2d_106, dtype=np.float32),
                            frame_bgr.shape)

    def track(self, frame_bgr: np.ndarray) -> bool:
        if self._lmk is None:
            return self.detect(frame_bgr)
        from insightface.app.common import Face
        lo, hi = self._lmk.min(axis=0), self._lmk.max(axis=0)
        face = Face(bbox=np.array([lo[0], lo[1], hi[0], hi[1]], dtype=np.float32))
        try:
            with self._lock:
                self._landmarker.get(frame_bgr, face)
            lmk = np.asarray(face.landmark_2d_106, dtype=np.float32)
            if not np.isfinite(lmk).all():
                raise ValueError("non-finite landmarks")
        except Exception as exc:
            log.debug("tracking lost: %s", exc)
            return self.detect(frame_bgr)
        return self._accept(lmk, frame_bgr.shape)


def make_cropper(engine: Optional["FommEngine"] = None, **kw) -> _BoxCropper:
    """InsightFace face tracking if it loads, else the Haar cascade."""
    app = get_face_analysis(force_cpu=getattr(engine, "force_cpu", False))
    if app is None:
        return FaceCropper(**kw)
    return LandmarkCropper(app, lock=getattr(engine, "lock", None), **kw)


def center_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    return img[y0:y0 + side, x0:x0 + side]


# ── sender ───────────────────────────────────────────────────────────────────

class MotionEncoder:
    """Webcam frame -> MotionState. Face crop plus FOMM's keypoint detector."""

    MAX_MISSES = 3          # failed detections in a row before we say "no face"

    def __init__(self, engine: FommEngine, det_interval: int = 30, crop_driving: bool = True):
        self.engine = engine
        self.det_interval = max(1, det_interval)
        self.crop_driving = crop_driving
        self._cropper = make_cropper(engine)
        self._since_detect = 0
        self._misses = 0
        self.last_crop_bgr: Optional[np.ndarray] = None

    def reset_tracking(self) -> None:
        self._cropper.reset()
        self._since_detect = 0
        self._misses = 0

    def extract(self, frame_bgr: np.ndarray) -> Optional[MotionState]:
        """The motion state for this frame, or None if no face is visible."""
        crop = self._crop(frame_bgr)
        if crop is None:
            return None
        bgr = cv2.resize(crop, (RENDER_SIZE, RENDER_SIZE), interpolation=cv2.INTER_AREA)
        self.last_crop_bgr = bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with self.engine.lock, torch.no_grad():
            kp = self.engine.kp_detector(self.engine.to_tensor(rgb))
        return MotionState(
            value=kp["value"][0].detach().cpu().numpy().astype(np.float32),
            jacobian=kp["jacobian"][0].detach().cpu().numpy().astype(np.float32))

    def _crop(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if not self.crop_driving:
            return center_square(frame_bgr)
        full = self._cropper.box is None or self._since_detect >= self.det_interval
        # A full detection every det_interval frames; in between the landmark
        # model follows the face from the previous frame's landmarks.
        found = (self._cropper.detect(frame_bgr) if full
                 else self._cropper.track(frame_bgr))
        if full:
            self._since_detect = 0
        if found:
            self._misses = 0
        else:
            self._misses += 1
            if self._cropper.box is None or self._misses >= self.MAX_MISSES:
                self.reset_tracking()
                return None
        self._since_detect += 1
        return self._cropper.crop(frame_bgr)


# ── receiver ─────────────────────────────────────────────────────────────────

class AvatarRenderer:
    """Holds one peer's source portrait and re-synthesises them from motion packets."""

    def __init__(self, engine: FommEngine, source_rgb: np.ndarray,
                 driving_multiplier: float = 1.0, adapt_scale: bool = True):
        self.engine = engine
        self.driving_multiplier = driving_multiplier
        self.adapt_scale = adapt_scale

        rgb = cv2.resize(center_square(source_rgb), (RENDER_SIZE, RENDER_SIZE),
                         interpolation=cv2.INTER_AREA)
        self.source_bgr_256 = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        with engine.lock, torch.no_grad():
            self.source = engine.to_tensor(rgb)
            self.kp_source = engine.kp_detector(self.source)

        self._ref: Optional[dict] = None
        self.last_frame_bgr = self.source_bgr_256       # until the first render

    def reset_reference(self) -> None:
        self._ref = None

    def inherit_reference(self, previous: "AvatarRenderer") -> None:
        """Keep the neutral pose `previous` was calibrated to. It describes the
        person driving, not the portrait, so it survives a change of portrait;
        only the motion scale is worked out again for the new face."""
        ref = previous._ref
        if ref is not None:
            with self.engine.lock, torch.no_grad():
                self._set_reference(ref["value"], ref["jacobian"])

    def _set_reference(self, value: torch.Tensor, jacobian: torch.Tensor) -> None:
        scale = 1.0
        if self.adapt_scale:
            try:
                from scipy.spatial import ConvexHull
                src = ConvexHull(self.kp_source["value"][0].cpu().numpy()).volume
                drv = ConvexHull(value[0].cpu().numpy()).volume
                scale = float(np.sqrt(src) / np.sqrt(drv))
            except Exception:                       # degenerate hull: leave unscaled
                scale = 1.0
        self._ref = {"value": value.clone(),
                     "jacobian": jacobian.clone(),
                     "jacobian_inv": torch.inverse(jacobian),
                     "scale": scale}

    def render(self, pkt) -> np.ndarray:
        """Compose an incoming MotionPacket against the source and decode a frame."""
        device = self.engine.device
        value = torch.from_numpy(pkt.value).to(device).float().reshape(1, -1, 2)
        jacobian = torch.from_numpy(pkt.jacobian).to(device).float().reshape(1, -1, 2, 2)

        with self.engine.lock, torch.no_grad():
            if self._ref is None or pkt.calibrate:
                self._set_reference(value, jacobian)
            ref = self._ref
            kp_driving = {
                "value": ((value - ref["value"]) * ref["scale"] * self.driving_multiplier
                          + self.kp_source["value"]),
                "jacobian": torch.matmul(torch.matmul(jacobian, ref["jacobian_inv"]),
                                         self.kp_source["jacobian"]),
            }
            out = self.engine.generator(self.source, kp_source=self.kp_source,
                                        kp_driving=kp_driving)
            img = out["prediction"][0].permute(1, 2, 0).detach().cpu().numpy()

        rgb = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        self.last_frame_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return self.last_frame_bgr


# ── avatar image helpers ─────────────────────────────────────────────────────

def load_avatar_rgb(path: str) -> np.ndarray:
    """The portrait, cropped to a square around the head with the same framing the
    webcam crop uses — FOMM animates a face-sized crop, not a whole photo."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image: {path}")
    cropper = make_cropper(smoothing=1.0)
    crop = cropper.crop(bgr) if cropper.detect(bgr) else None
    if crop is None:
        crop = center_square(bgr)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def encode_avatar_jpeg(rgb: np.ndarray, max_dim: int = 512, quality: int = 90) -> bytes:
    """JPEG-compress a portrait for the one-time transfer at call setup."""
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        s = max_dim / max(h, w)
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("failed to JPEG-encode avatar")
    return buf.tobytes()


def decode_avatar_jpeg(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("corrupt avatar JPEG")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
