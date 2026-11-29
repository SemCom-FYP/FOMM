# coding: utf-8
"""
Wire format for the FOMM conference datachannels.

Two payload families, each self-describing via a one-byte magic:

  'M' motion  — one First Order Motion Model keypoint set (fixed 130 bytes)
  'B' blob    — a chunk of a larger reliable transfer (the avatar JPEG)

Audio is not carried on the datachannels: it goes through the translation
server as Opus (see audio_relay.py), with the same `t_ms` capture clock as the
motion packets here.

A FOMM motion vector is what the keypoint detector returns for one frame:
10 keypoints, each a 2-D position in [-1, 1] and a 2x2 local Jacobian (the
affine deformation around that keypoint) — 10 * (2 + 4) = 60 numbers, 120 bytes
as int16 fixed-point. All integers are little-endian.
"""

import struct
from dataclasses import dataclass
from typing import Optional

import numpy as np

VERSION = 1

MAGIC_MOTION = ord("M")
MAGIC_BLOB = ord("B")

# ── Motion ────────────────────────────────────────────────────────────────────

N_KP = 10                       # keypoints in FOMM's vox-256 model
FLAG_CALIBRATE = 1 << 0         # "treat this frame as the new neutral reference"

# Fixed-point scales. Positions live in [-1, 1]; Jacobians start at the identity
# and stay within a few units, so ±8 leaves room. The reciprocal is the step.
Q_VALUE = 16384.0               # range ±2,  step 6.1e-5
Q_JACOBIAN = 4096.0             # range ±8,  step 2.4e-4

_MOTION_HEADER = struct.Struct("<BBHIBB")   # magic, version, seq, t_ms, flags, n_kp
MOTION_HEADER_SIZE = _MOTION_HEADER.size    # 10
MOTION_VALUES = N_KP * 2 + N_KP * 4         # 60
MOTION_PACKET_SIZE = MOTION_HEADER_SIZE + MOTION_VALUES * 2   # 130 bytes


@dataclass
class MotionPacket:
    seq: int
    t_ms: int
    calibrate: bool
    value: np.ndarray           # (N_KP, 2) float32
    jacobian: np.ndarray        # (N_KP, 2, 2) float32

    @property
    def nbytes(self) -> int:
        return MOTION_PACKET_SIZE


def pack_motion(seq: int, t_ms: int, value: np.ndarray, jacobian: np.ndarray,
                calibrate: bool = False) -> bytes:
    """Serialise one keypoint set. `value` is (N_KP, 2), `jacobian` (N_KP, 2, 2)."""
    flags = FLAG_CALIBRATE if calibrate else 0
    header = _MOTION_HEADER.pack(
        MAGIC_MOTION, VERSION, seq & 0xFFFF, t_ms & 0xFFFFFFFF, flags, N_KP)
    q = np.empty(MOTION_VALUES, dtype=np.int16)
    q[:N_KP * 2] = _clip16(np.asarray(value, dtype=np.float32).reshape(-1) * Q_VALUE)
    q[N_KP * 2:] = _clip16(np.asarray(jacobian, dtype=np.float32).reshape(-1) * Q_JACOBIAN)
    return header + q.tobytes()


def unpack_motion(data: bytes) -> MotionPacket:
    magic, version, seq, t_ms, flags, n_kp = _MOTION_HEADER.unpack_from(data, 0)
    if magic != MAGIC_MOTION:
        raise ValueError(f"not a motion packet (magic={magic:#x})")
    if version != VERSION:
        raise ValueError(f"unsupported motion version {version}")
    if n_kp != N_KP:
        raise ValueError(f"peer uses {n_kp} keypoints, we expect {N_KP}")
    if len(data) < MOTION_PACKET_SIZE:
        raise ValueError(f"motion packet short: {len(data)} < {MOTION_PACKET_SIZE}")

    q = np.frombuffer(data, dtype=np.int16, offset=MOTION_HEADER_SIZE,
                      count=MOTION_VALUES).astype(np.float32)
    return MotionPacket(
        seq=seq,
        t_ms=t_ms,
        calibrate=bool(flags & FLAG_CALIBRATE),
        value=(q[:N_KP * 2] / Q_VALUE).reshape(N_KP, 2),
        jacobian=(q[N_KP * 2:] / Q_JACOBIAN).reshape(N_KP, 2, 2),
    )


def _clip16(x):
    return np.clip(np.rint(x), -32768, 32767).astype(np.int16)


# ── Blob (reliable chunked transfer, used for the avatar JPEG) ────────────────

_BLOB_HEADER = struct.Struct("<BBBHH")      # magic, version, blob_id, chunk, total
BLOB_HEADER_SIZE = _BLOB_HEADER.size        # 7
BLOB_CHUNK_BYTES = 8 * 1024


def pack_blob(blob_id: int, payload: bytes, chunk_bytes: int = BLOB_CHUNK_BYTES):
    """Yield the chunk frames for one blob transfer."""
    total = max(1, (len(payload) + chunk_bytes - 1) // chunk_bytes)
    for i in range(total):
        piece = payload[i * chunk_bytes:(i + 1) * chunk_bytes]
        yield _BLOB_HEADER.pack(MAGIC_BLOB, VERSION, blob_id & 0xFF, i, total) + piece


class BlobReassembler:
    """Collects blob chunks; `feed` returns the payload once the last one lands."""

    def __init__(self):
        self._id: Optional[int] = None
        self._parts: dict[int, bytes] = {}
        self._total = 0

    def feed(self, data: bytes) -> Optional[bytes]:
        magic, version, blob_id, chunk, total = _BLOB_HEADER.unpack_from(data, 0)
        if magic != MAGIC_BLOB or version != VERSION:
            raise ValueError("not a blob chunk")
        if blob_id != self._id:
            self._id, self._parts, self._total = blob_id, {}, total
        self._parts[chunk] = data[BLOB_HEADER_SIZE:]
        if len(self._parts) < self._total:
            return None
        out = b"".join(self._parts[i] for i in range(self._total))
        self._id, self._parts, self._total = None, {}, 0
        return out


def peek_magic(data: bytes) -> int:
    return data[0] if data else 0


def diff_t_ms(a: int, b: int) -> int:
    """a - b for two t_ms clocks that wrap at 2**32, assuming the true gap is
    under ~24 days (2**31 ms) so the wrap direction is unambiguous."""
    d = (a - b) & 0xFFFFFFFF
    return d - 0x100000000 if d >= 0x80000000 else d
