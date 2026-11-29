# coding: utf-8
"""
Offline checks for the FOMM conference, with no camera, microphone, network or
second machine.

    python -m fomm_conference.selftest            # from the first-order-model folder
    python -m fomm_conference.selftest --skip codec

Stage 1  wire format: motion packet round-trip and its quantisation error
Stage 2  A/V sync: motion queues until the audio playhead reaches it
Stage 3  Opus voice codec round-trip
Stage 4  FOMM codec: keypoints -> pack -> unpack -> render, needs a checkpoint
"""

import argparse
import os
import sys
import time

import numpy as np

from . import protocol as P
from .media import AVSync, MotionJitterBuffer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_failures: list = []


def check(label: str, ok: bool, detail: str = ""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
    if not ok:
        _failures.append(label)


def stage_protocol():
    print("\nStage 1: wire format")
    rng = np.random.default_rng(0)
    value = rng.uniform(-0.9, 0.9, (P.N_KP, 2)).astype(np.float32)
    jac = (np.eye(2) + rng.normal(0, 0.3, (P.N_KP, 2, 2))).astype(np.float32)
    data = P.pack_motion(7, 123456, value, jac, calibrate=True)
    check("fixed packet size", len(data) == P.MOTION_PACKET_SIZE == 130, f"{len(data)} B")
    pkt = P.unpack_motion(data)
    check("header survives", pkt.seq == 7 and pkt.t_ms == 123456 and pkt.calibrate)
    check("position error within half a step",
          float(np.abs(pkt.value - value).max()) <= 0.5 / P.Q_VALUE + 1e-7,
          f"{np.abs(pkt.value - value).max():.2e}")
    check("jacobian error within half a step",
          float(np.abs(pkt.jacobian - jac).max()) <= 0.5 / P.Q_JACOBIAN + 1e-7,
          f"{np.abs(pkt.jacobian - jac).max():.2e}")
    bad = bytearray(data)
    bad[9] = 21                                   # a LivePortrait-sized keypoint count
    try:
        P.unpack_motion(bytes(bad))
        check("a peer with another keypoint count is rejected", False)
    except ValueError:
        check("a peer with another keypoint count is rejected", True)
    blob = bytes(range(256)) * 100
    r = P.BlobReassembler()
    out = None
    for chunk in P.pack_blob(1, blob):
        out = r.feed(chunk)
    check("avatar blob round-trips", out == blob, f"{len(blob)} B")
    check("t_ms wrap-around difference", P.diff_t_ms(5, 0xFFFFFFFB) == 10)


def _motion_at(seq: int, t_ms: int) -> P.MotionPacket:
    return P.MotionPacket(seq, t_ms, False, np.zeros((P.N_KP, 2), np.float32),
                          np.tile(np.eye(2, dtype=np.float32), (P.N_KP, 1, 1)))


def stage_sync():
    print("\nStage 2: A/V sync")
    sync, buf = AVSync(), MotionJitterBuffer()
    check("no playhead before audio", sync.playhead_t_ms() is None)
    for i in range(20):
        buf.put(_motion_at(i, 1000 + i * 50))
    sync.note_audio_push(1500, 0.0)               # audio at t=1500 is audible now
    pkt = buf.take_due(sync.playhead_t_ms(), 10.0)
    check("renders the newest packet the playhead has reached",
          pkt is not None and pkt.t_ms == 1500, f"t={pkt.t_ms if pkt else None}")
    check("later packets keep waiting", buf.take_due(sync.playhead_t_ms(), 10.0) is None)
    time.sleep(0.12)
    later = buf.take_due(sync.playhead_t_ms(), 10.0)
    check("playhead advances with the clock", later is not None and later.t_ms >= 1550,
          f"t={later.t_ms if later else None}")
    free = MotionJitterBuffer()
    free.put(_motion_at(0, 10))
    free.put(_motion_at(1, 60))
    check("video runs free when a peer sends no audio",
          free.take_due(None, 10.0).t_ms == 60)


def stage_audio(kbps: float = 24.0):
    print("\nStage 3: Opus voice codec")
    try:
        from .opus_codec import FRAME_SAMPLES, SAMPLE_RATE, OpusDecoder, OpusEncoder
        enc, dec = OpusEncoder(kbps), OpusDecoder()
    except Exception as exc:
        check("Opus available (pip install PyOgg)", False, str(exc))
        return
    t = np.arange(FRAME_SAMPLES * 50) / SAMPLE_RATE
    speech = (0.3 * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    sizes, out = [], []
    for i in range(50):
        pkt = enc.encode(speech[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES])
        sizes.append(len(pkt))
        out.append(dec.decode(pkt))
    pcm = np.concatenate(out)
    check("one 20 ms frame per packet", all(o.size == FRAME_SAMPLES for o in out))
    check("decoded audio is non-silent", np.isfinite(pcm).all() and np.abs(pcm).max() > 0.01,
          f"peak {np.abs(pcm).max():.2f}")
    check("bitrate near target", np.mean(sizes) * 8 / 0.02 / 1000 < kbps * 1.6,
          f"{np.mean(sizes) * 8 / 0.02 / 1000:.1f} kbps")


def stage_codec(source: str, checkpoint, cpu: bool):
    print("\nStage 4: FOMM keypoints -> wire -> render")
    from .fomm_codec import (AvatarRenderer, FommEngine, MotionEncoder, decode_avatar_jpeg,
                             encode_avatar_jpeg, load_avatar_rgb)
    try:
        engine = FommEngine(checkpoint_path=checkpoint, force_cpu=cpu)
    except FileNotFoundError as exc:
        check("checkpoint present", False, str(exc))
        return
    print(f"  device: {engine.device}")
    if not os.path.exists(source):
        check("source image present", False, source)
        return
    rgb = load_avatar_rgb(source)
    jpeg = encode_avatar_jpeg(rgb)
    check("avatar JPEG round-trips", decode_avatar_jpeg(jpeg).shape[2] == 3,
          f"{len(jpeg) / 1024:.0f} KiB")

    encoder = MotionEncoder(engine, crop_driving=False)
    frame_bgr = np.ascontiguousarray(rgb[..., ::-1])
    t0 = time.perf_counter()
    state = encoder.extract(frame_bgr)
    check("keypoints extracted", state is not None and state.value.shape == (P.N_KP, 2),
          f"{(time.perf_counter() - t0) * 1000:.0f} ms")
    pkt = P.unpack_motion(P.pack_motion(0, 0, state.value, state.jacobian, calibrate=True))
    renderer = AvatarRenderer(engine, decode_avatar_jpeg(jpeg))
    t0 = time.perf_counter()
    frame = renderer.render(pkt)
    check("frame rendered", frame.shape == (256, 256, 3),
          f"{(time.perf_counter() - t0) * 1000:.0f} ms")
    still = np.abs(frame.astype(np.int16) - renderer.source_bgr_256.astype(np.int16)).mean()
    check("the calibration frame reproduces the portrait", still < 12.0, f"mean diff {still:.1f}")
    moved = _motion_at(1, 50)
    moved.value = pkt.value + np.array([0.05, 0.0], np.float32)
    moved.jacobian = pkt.jacobian
    frame2 = renderer.render(moved)
    check("shifted keypoints change the picture",
          np.abs(frame2.astype(np.int16) - frame.astype(np.int16)).mean() > 0.3)


def main(argv=None):
    p = argparse.ArgumentParser(description="Self-test for the FOMM conference")
    p.add_argument("--source", default=os.path.join(
        os.path.dirname(HERE), "LivePortrait", "assets", "examples", "source", "s6.jpg"))
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--skip", nargs="*", default=[], choices=["protocol", "sync", "audio", "codec"])
    args = p.parse_args(argv)

    if "protocol" not in args.skip:
        stage_protocol()
    if "sync" not in args.skip:
        stage_sync()
    if "audio" not in args.skip:
        stage_audio()
    if "codec" not in args.skip:
        stage_codec(args.source, args.checkpoint, args.cpu)
    print()
    if _failures:
        print(f"{len(_failures)} check(s) FAILED: " + ", ".join(_failures))
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
