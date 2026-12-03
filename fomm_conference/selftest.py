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
Stage 5  keypoint smoothing: the receiver's One-Euro filter
Stage 6  crop box: float, with a dead zone against detector noise
Stage 7  Jacobian taming: clamp and pull towards the identity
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


def stage_smooth():
    print("\nStage 5: keypoint smoothing (One-Euro)")
    from .fomm_codec import KeypointSmoother
    rng = np.random.default_rng(1)
    base_v = rng.uniform(-0.5, 0.5, (P.N_KP, 2)).astype(np.float32)
    base_j = (np.eye(2) + rng.normal(0, 0.2, (P.N_KP, 2, 2))).astype(np.float32)
    noise = 0.005                                   # detector-like tremble

    # A still face with jitter: the output should shake far less than the input.
    sm = KeypointSmoother()
    raw, out = [], []
    for i in range(100):                            # 5 s at 20 fps
        v = base_v + rng.normal(0, noise, base_v.shape).astype(np.float32)
        j = base_j + rng.normal(0, noise, base_j.shape).astype(np.float32)
        fv, _ = sm(i * 50, v, j)
        if i >= 20:
            raw.append(v)
            out.append(fv)
    ratio = float(np.std(np.diff(out, axis=0)) / np.std(np.diff(raw, axis=0)))
    check("still-face jitter reduced", ratio < 0.5, f"frame-to-frame shake x{ratio:.2f}")

    # A real move (0.2 units in 100 ms, like a mouth opening) is followed promptly.
    sm = KeypointSmoother()
    sm(0, base_v, base_j)
    t, reached = 0, None
    for i in range(1, 30):
        t = i * 50
        v = base_v + np.float32(min(t, 100) / 100 * 0.2)
        fv, _ = sm(t, v, base_j)
        if reached is None and float(np.abs(fv - v).max()) < 0.02:
            reached = t
    check("a fast move is tracked within 250 ms", reached is not None and reached <= 250,
          f"within 10% after {reached} ms")

    # Stale packets don't move it; a long gap restarts it; t_ms wrap is handled.
    sm = KeypointSmoother()
    first, _ = sm(1000, base_v, base_j)
    stale, _ = sm(900, base_v + 1, base_j)
    check("stale packet ignored", np.array_equal(first, stale))
    jumped, _ = sm(5000, base_v + 1, base_j)
    check("long gap restarts the filter", np.allclose(jumped, base_v + 1))
    sm = KeypointSmoother()
    sm(0xFFFFFFF0, base_v, base_j)
    wrapped, _ = sm(0x20, base_v + 0.01, base_j)    # 48 ms later, across the wrap
    check("t_ms wrap treated as a short step",
          not np.allclose(wrapped, base_v + 0.01) and not np.allclose(wrapped, base_v))


def stage_crop():
    print("\nStage 6: crop box (float, dead zone)")
    from .fomm_codec import _BoxCropper
    rng = np.random.default_rng(2)
    shape = (480, 640, 3)
    face = 150.0                                    # face size, px

    def feed(c, cx, cy, size, jitter=3.0):
        c._frame_face(cx + rng.normal(0, jitter), cy + rng.normal(0, jitter),
                      size * (1 + rng.normal(0, 0.015)), shape)
        return c.box

    # A still face with detector-like noise: the crop must not move at all.
    c = _BoxCropper()
    boxes = {feed(c, 320, 240, face) for _ in range(200)}
    check("still face: crop holds still", len(boxes) == 1, f"{len(boxes)} distinct boxes")

    # A real move: the box follows, then settles centred on the face and stops.
    c = _BoxCropper()
    for _ in range(10):
        feed(c, 320, 240, face)
    for i in range(1, 11):
        feed(c, 320 + 8 * i, 240, face)             # 80 px to the right in 10 frames
    tail = [feed(c, 400, 240, face) for _ in range(60)]
    x0, y0, side = tail[-1]
    off = abs(x0 + side / 2 - 400)
    check("moved face: crop re-centres", off < 0.04 * side, f"{off:.1f} px off")
    check("moved face: crop then stops", len(set(tail[-30:])) == 1,
          f"{len(set(tail[-30:]))} distinct boxes in the last 30 frames")

    # Near the frame edge the crop stays inside the image.
    c = _BoxCropper()
    for _ in range(20):
        x0, y0, side = feed(c, 20, 20, 300)
    frame = np.zeros(shape, np.uint8)
    crop = c.crop(frame)
    check("crop stays inside the frame",
          x0 >= 0 and y0 >= 0 and crop.shape[0] == crop.shape[1] == side, f"{c.box}")


def stage_jacobian():
    print("\nStage 7: Jacobian taming (clamp + pull to identity)")
    import torch
    from .fomm_codec import tame_jacobian
    eye = torch.eye(2)

    def rot(deg):
        r = np.radians(deg)
        return torch.tensor([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]], dtype=torch.float32)

    out = tame_jacobian(eye.expand(1, 10, 2, 2).clone())
    check("identity (the calibration frame) is left alone",
          torch.allclose(out, eye.expand(1, 10, 2, 2), atol=1e-5))
    plain = rot(20) @ torch.diag(torch.tensor([1.3, 0.9]))
    check("blend=1, no clamp: untouched",
          torch.allclose(tame_jacobian(plain, 1.0, None), plain, atol=1e-6))
    wild = rot(30) @ torch.diag(torch.tensor([4.0, 0.1])) @ rot(-10)
    s = torch.linalg.svdvals(tame_jacobian(wild, 1.0, 1.5))
    check("extreme stretch clamped", float(s.max()) <= 1.5 + 1e-4 and float(s.min()) >= 1 / 1.5 - 1e-4,
          f"singular values {s.tolist()}")
    r = rot(25)
    kept = tame_jacobian(r, 1.0, 1.5)
    check("a pure rotation survives the clamp", torch.allclose(kept, r, atol=1e-5))
    half = tame_jacobian(plain, 0.5, None)
    check("blend 0.5 lands half-way to the identity",
          torch.allclose(half, 0.5 * plain + 0.5 * eye, atol=1e-6))


def main(argv=None):
    p = argparse.ArgumentParser(description="Self-test for the FOMM conference")
    p.add_argument("--source", default=os.path.join(
        os.path.dirname(HERE), "LivePortrait", "assets", "examples", "source", "s6.jpg"))
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--skip", nargs="*", default=[], choices=["protocol", "sync", "audio", "codec", "smooth", "crop", "jacobian"])
    args = p.parse_args(argv)

    if "protocol" not in args.skip:
        stage_protocol()
    if "sync" not in args.skip:
        stage_sync()
    if "audio" not in args.skip:
        stage_audio()
    if "codec" not in args.skip:
        stage_codec(args.source, args.checkpoint, args.cpu)
    if "smooth" not in args.skip:
        stage_smooth()
    if "crop" not in args.skip:
        stage_crop()
    if "jacobian" not in args.skip:
        stage_jacobian()
    print()
    if _failures:
        print(f"{len(_failures)} check(s) FAILED: " + ", ".join(_failures))
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
