# coding: utf-8
"""
Conference participant.

    python -m fomm_conference.client --room demo --name Alice --avatar face.jpg

(run from the first-order-model folder; the First Order Motion Model version of
the LivePortrait conference — same call, signaling, audio and A/V sync)

Threading: aiortc owns an asyncio loop on a background thread; Qt (PySide6)
owns the main thread. Torch work never touches the loop — capture, motion extraction,
rendering and audio coding each run on their own thread and hand finished
buffers across with `call_soon_threadsafe` or a one-deep mailbox.

A/V sync: audio is the master clock, because the speaker drains at a rate we
do not control. Motion and audio both carry the sender's capture timestamp,
and motion waits in a per-peer queue until the instant it was captured comes
up on that peer's audio playhead — see AVSync and MotionJitterBuffer.

Audio goes through the translation server as Opus, not over the datachannels —
see audio_relay.py. The server forwards a voice untouched, or translates it
first when this listener asked for another language (chosen in the lobby, or
--hear es, for the whole call). Every voice packet keeps the sender's capture timestamp, so a
speaker's video is still rendered against the voice you actually hear, original
or translated.

Your portrait can be changed during the call (I): the new one is sent to
everyone in the room over the same reliable channel as the first.

Whoever is being translated for you also gets captions on their tile: the
translated text the server sends along with the voice.
"""

import argparse
import asyncio
import json
import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from aiortc import RTCIceServer

from . import protocol as P
from . import ui
from .audio_relay import DEFAULT_SERVER, AudioRelay, lang_name
from .opus_codec import SAMPLE_RATE
from .media import (AVSync, CameraReader, LatestSlot, MicReader,
                    MotionJitterBuffer, SpeakerMixer, list_devices,
                    probe_input_rate)
from .fomm_codec import (DEFAULT_CONFIG, JACOBIAN_BLEND, JACOBIAN_MAX_STRETCH, SEGMENTERS,
                         SMOOTH_BETA, SMOOTH_MIN_CUTOFF, AvatarRenderer, FommEngine,
                         KeypointSmoother, MotionEncoder, decode_avatar_jpeg,
                         default_checkpoint, encode_avatar_jpeg, load_avatar_rgb)
from .peer import DEFAULT_STUN, NeuralPeer, RateMeter, build_ice_servers
from .signaling import DEFAULT_PORT, SignalingClient

log = logging.getLogger("client")

WINDOW_TITLE = "Neural Conference (FOMM)"
DEFAULT_SIGNALING = f"ws://127.0.0.1:{DEFAULT_PORT}/ws"
# Sample portraits for the lobby: FOMM ships none, so borrow LivePortrait's if it
# sits next to this folder. Without them the lobby still works with "Browse…".
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES_DIR = next((d for d in (
    os.path.join(_ROOT, "assets", "examples"),
    os.path.join(os.path.dirname(_ROOT), "LivePortrait", "assets", "examples", "source"))
    if os.path.isdir(d)), None)

# How far ahead of the audio playhead a motion packet may be and still be
# rendered now instead of waiting another tick. Kept small because it lands
# entirely on the leading side, and video that runs ahead of a voice is far
# more noticeable than video that trails it (ITU-R BT.1359 puts the bounds at
# roughly +45 ms against -125 ms).
AV_SYNC_SLACK_MS = 10

# Translated speech comes back in bursts faster than it plays, so its ring buffer
# has to hold a whole utterance rather than the default 1.5 s.
VOICE_BUFFER_S = 30.0
MIC_CHUNK_MS = 20            # one Opus frame

CAPTION_HOLD_S = 5.0         # a caption stays this long after its voice ends
CAPTION_KEEP = 3             # utterances kept; the tile shows the newest lines

# Cycle for the "Render" control (D): 1 decodes every due packet, N>1 decodes
# only every Nth and reuses the previous frame otherwise — see webcam_inference.py's
# --decode_every, which this mirrors. Trades a peer's own update rate for GPU time
# the round-robin can spend on the rest of the room (and on self-preview).
DECODE_EVERY_LEVELS = [1, 2, 3, 4]

# A peer who sends no motion for this long (no face in their camera, or a stalled
# link) is shown as their reference image rather than frozen on the last frame.
NO_MOTION_TIMEOUT_S = 1.0


class CaptionTrack:
    """The translated text of one participant's recent speech. Written by the
    event loop, read by the GUI."""

    def __init__(self):
        self._lock = threading.Lock()
        self._parts: dict = {}              # utterance number -> text, oldest first
        self._until = 0.0

    def update(self, utterance: int, text: str):
        """New or longer text for an utterance."""
        with self._lock:
            now = time.monotonic()
            if now > self._until:
                self._parts.clear()         # the old caption had already gone
            self._parts[utterance] = text.strip()
            while len(self._parts) > CAPTION_KEEP:
                del self._parts[next(iter(self._parts))]
            self._until = now + CAPTION_HOLD_S

    def keep_alive(self):
        """The translated voice is still playing: don't let the text expire."""
        with self._lock:
            now = time.monotonic()
            if now <= self._until:
                self._until = now + CAPTION_HOLD_S

    def text(self) -> str:
        with self._lock:
            if time.monotonic() > self._until:
                return ""
            return " ".join(self._parts.values())


@dataclass
class RemoteState:
    """Everything we keep about one other participant."""
    peer_id: str
    name: str
    renderer: Optional[AvatarRenderer] = None
    avatar_jpeg: Optional[bytes] = None
    status: str = "connecting…"
    # Deep enough to hold the motion that arrives while a translated voice is
    # still on its way: the face waits for the voice it is lip-syncing to.
    pending_motion: MotionJitterBuffer = field(
        default_factory=lambda: MotionJitterBuffer(maxlen=400))
    av_sync: AVSync = field(default_factory=AVSync)
    voice_translated: bool = False       # the voice you hear from them is translated
    captions: CaptionTrack = field(default_factory=CaptionTrack)
    sync_drift_ms: float = 0.0
    frames_rendered: int = 0
    render_ms: float = 0.0
    last_seq: int = -1
    lost: int = 0
    due_count: int = 0           # due packets seen, for the decode-every cadence
    last_motion_at: float = 0.0  # perf_counter of the newest motion received or due


class ConferenceApp:
    def __init__(self, args):
        self.args = args
        self.running = True
        self.peers: dict[str, NeuralPeer] = {}
        self.remotes: dict[str, RemoteState] = {}
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.signaling: Optional[SignalingClient] = None
        self._relay_task: Optional[asyncio.Task] = None

        self._motion_seq = 0
        self._calibrate_next = True
        self._tx_video = RateMeter()
        self._tx_audio = RateMeter()
        self._extract_ms = 0.0
        self._lock = threading.Lock()                # guards remote portrait swaps
        self._avatar_lock = threading.Lock()         # guards your own portrait
        self._avatar_id = 1                          # blob id of the portrait being sent
        self._avatar_changing = False
        self.decode_every = (args.decode_every
                             if args.decode_every in DECODE_EVERY_LEVELS else 1)
        self._self_due_count = 0

        self.ice_servers = _ice_servers(args)
        print(f"  ICE: {_describe_ice(self.ice_servers)}")

        print("Loading First Order Motion Model …")
        self.engine = FommEngine(args.config, args.checkpoint, force_cpu=args.cpu)
        print(f"  device: {self.engine.device}")

        self.avatar_rgb = load_avatar_rgb(args.avatar)
        self.avatar_jpeg = encode_avatar_jpeg(self.avatar_rgb, quality=args.avatar_quality)
        print(f"  avatar: {args.avatar}  ({len(self.avatar_jpeg) / 1024:.0f} KiB on the wire)")

        self.encoder = MotionEncoder(self.engine, det_interval=args.det_interval,
                                     crop_driving=not args.no_crop)
        # --camera -1 skips the webcam entirely: useful for a listen-only
        # client testing translation on a machine with only one camera, since
        # a peer still gets this client's audio and avatar either way — only
        # its own motion (and so its rendered tile) never appears.
        self.camera = (CameraReader(args.camera, args.width, args.height)
                       if args.camera >= 0 else None)

        # Your own avatar, rendered from your own motion vectors exactly as the
        # other side will render it — so you see what they see. Switchable in
        # the call; the renderer is built on first use if it starts off.
        self.self_renderer: Optional[AvatarRenderer] = None
        self.self_preview = False                   # rendering your own avatar right now
        self.fix_background = args.fix_background is not False  # B in the call
        self._self_building = False
        self._notices: "queue.Queue[str]" = queue.Queue()
        if args.preview_self:
            print("  building self-preview renderer …")
            self._build_self_renderer()
        self.self_slot = LatestSlot()
        self.self_motion = LatestSlot()             # newest own packet, for the self render
        self.self_view = "avatar"                   # which one fills the tile: avatar | camera
        self._self_renders = RateMeter()             # for the self render fps

        # Audio: Opus through the translation server (audio_relay.py). The relay
        # is built now so a missing Opus library fails at start, and connects once
        # signaling has told us our id.
        self.relay: Optional[AudioRelay] = None
        self.speaker: Optional[SpeakerMixer] = None
        self.mic: Optional[MicReader] = None
        if not args.no_audio:
            print(f"  audio: Opus {args.opus_kbps:g} kbps via {args.translate_server}")
            print(f"  language: you speak {lang_name(args.speaks)}, you hear "
                  f"{lang_name(args.hear) if args.hear else 'original voices'}")
            self.relay = AudioRelay(
                args.translate_server, args.room, args.name, speaks=args.speaks,
                hear=args.hear or None, token=args.translate_token,
                bitrate_kbps=args.opus_kbps, transport=args.voice_transport,
                ice_servers=self.ice_servers, on_voice=self._on_voice,
                on_tx=self._tx_audio.add, on_rx=self._on_voice_rx,
                on_caption=self._on_caption,
                on_notice=self._notices.put)
            self.speaker = SpeakerMixer(SAMPLE_RATE, device=args.output_device)

    # ── threads ──────────────────────────────────────────────────────────────

    def start_workers(self):
        for target in (self._capture_loop, self._render_loop):
            threading.Thread(target=target, daemon=True).start()
        if self.relay is not None:
            self.speaker.start()
            rate = probe_input_rate(self.args.input_device)
            self.relay.mic_rate = rate
            self.mic = MicReader(
                self._on_mic_chunk,
                chunk_samples=int(rate * MIC_CHUNK_MS / 1000),
                device=self.args.input_device, sample_rate=rate)
            self.mic.start()
            print(f"  mic: {self.mic.name} @ {self.mic.sample_rate} Hz, "
                  f"{MIC_CHUNK_MS} ms chunks")

    def _capture_loop(self):
        """Webcam -> motion vector -> every peer."""
        if self.camera is None:
            return
        period = 1.0 / max(self.args.fps, 1)
        next_tick = time.perf_counter()
        while self.running:
            now = time.perf_counter()
            if now < next_tick:
                time.sleep(min(period, next_tick - now))
                continue
            next_tick = max(now, next_tick + period)

            frame = self.camera.read()
            if frame is None:
                continue

            # Stamped at the grab, not after extraction: the timestamp has to
            # mark when the pose happened, or the far side lines its render up
            # against our extraction time and the face trails the voice.
            cap_t_ms = int(time.monotonic() * 1000) & 0xFFFFFFFF

            t0 = time.perf_counter()
            try:
                state = self.encoder.extract(frame)
            except Exception:
                # One bad frame must not kill the capture thread (and with it
                # our video for the rest of the call).
                log.exception("motion extraction failed; resetting the face tracker")
                self.encoder.reset_tracking()
                state = None
            self._extract_ms = (time.perf_counter() - t0) * 1000
            if state is None:
                self.self_slot.put(("noface", frame))
                continue

            calibrate = self._calibrate_next
            self._calibrate_next = False
            payload = P.pack_motion(
                self._motion_seq, cap_t_ms, state.value, state.jacobian,
                calibrate=calibrate)
            self._motion_seq += 1
            # Counted once, not once per peer: this is the per-stream rate, the
            # number that is comparable to a conventional codec's bitrate.
            self._tx_video.add(len(payload))

            self._broadcast_motion(payload)
            self.self_slot.put(("ok", self.encoder.last_crop_bgr))
            if self.self_preview:
                # Rendered on the render thread, not here: a warp on this
                # thread would slow down the motion everyone else receives.
                self.self_motion.put(payload)

    def _broadcast_motion(self, payload: bytes):
        if self.loop is None:
            return
        for peer in list(self.peers.values()):
            self.loop.call_soon_threadsafe(_swallow, peer.send_motion, payload)

    def _on_mic_chunk(self, pcm: np.ndarray):
        # The callback only fires once the whole block has been captured, so
        # "now" is the *end* of the window. The wire timestamp marks the first
        # sample instead, which is the one the far side hears first — stamping
        # it "now" would hand every chunk to the receiver late and let video run
        # ahead of the voice.
        span_ms = pcm.size / self.mic.sample_rate * 1000
        t_ms = int(time.monotonic() * 1000 - span_ms) & 0xFFFFFFFF
        self.relay.send_mic(pcm, t_ms)              # encodes + hands off; never blocks

    def _on_voice(self, peer_id: str, t_ms: int, pcm: np.ndarray, translated: bool):
        """A decoded voice packet from the server (event-loop thread).

        `t_ms` is the sender's capture clock: the packet's own for an original
        voice, the source speech's for a translated one. Pushing it into the
        peer's ring buffer and anchoring `t_ms` to the moment it becomes audible
        is what tells the renderer which of that peer's motion packets belongs
        to the sound now coming out of the speaker."""
        if self.speaker is None:
            return
        remote = self.remotes.get(peer_id)
        if remote is not None:
            if translated != remote.voice_translated:
                remote.voice_translated = translated
                self.speaker.drop(peer_id)          # cut the other version's backlog
            # Measured before the push, so it counts only what has to play out
            # first; the device's own buffering sits behind that again and is
            # large enough on Windows to matter for lip sync.
            delay_ms = self.speaker.backlog_ms(peer_id) + self.speaker.output_latency_ms
            remote.av_sync.note_audio_push(t_ms, delay_ms)
        self.speaker.push(peer_id, pcm, cap_s=VOICE_BUFFER_S if translated else None)

    def _on_voice_rx(self, peer_id: str, nbytes: int):
        peer = self.peers.get(peer_id)
        if peer is not None:
            peer.stats_rx.add_audio(nbytes)

    def _on_caption(self, peer_id: str, utterance: int, text: str):
        remote = self.remotes.get(peer_id)
        if remote is not None:
            remote.captions.update(utterance, text)

    def cycle_decode_every(self):
        """D in the call: 1 -> 2 -> 3 -> 4 -> back to 1 (full rate)."""
        idx = DECODE_EVERY_LEVELS.index(self.decode_every)
        self.decode_every = DECODE_EVERY_LEVELS[(idx + 1) % len(DECODE_EVERY_LEVELS)]
        label = ("full rate" if self.decode_every == 1
                 else f"1/{self.decode_every} rate")
        self._notices.put(f"Render: {label} (more GPU time for the rest of the room)")

    def _render_loop(self):
        """Round-robins the GPU across every peer that has a fresh motion vector.

        Warp+decode is the most expensive step in the whole system and it runs
        once per participant on screen, so peers take strict turns. Each one
        renders a single vector per turn and everything the GPU missed while it
        was busy elsewhere is discarded, so a slow GPU costs frames rather than
        building a backlog and letting latency grow with the room.

        Which vector that is comes from the peer's audio playhead rather than
        from arrival order: the buffer hands back the newest packet whose
        capture instant has actually reached the speaker, so lip motion lands
        with the voice instead of a chunk ahead of it. The pick aims at where
        the playhead will be once this render finishes rather than where it is
        now — on CPU a warp costs more than a hundred milliseconds, which is
        the difference between lip sync and a face a beat behind the voice.
        """
        min_period = 1.0 / self.args.max_render_fps if self.args.max_render_fps else 0.0
        last_render: dict[str, float] = {}
        while self.running:
            work = self._render_self(last_render, min_period)
            for remote in list(self.remotes.values()):
                if remote.renderer is None:
                    continue
                now = time.perf_counter()
                if now - last_render.get(remote.peer_id, 0.0) < min_period:
                    continue
                playhead = remote.av_sync.playhead_t_ms()
                pkt = remote.pending_motion.take_due(
                    playhead, AV_SYNC_SLACK_MS + remote.render_ms)
                if pkt is None:
                    continue
                work = True
                last_render[remote.peer_id] = now
                remote.last_motion_at = time.perf_counter()
                remote.due_count += 1
                if remote.due_count % self.decode_every != 0:
                    continue        # tile keeps showing renderer.last_frame_bgr
                try:
                    remote.renderer.render(pkt)
                except Exception as exc:
                    log.warning("[%s] render failed: %s", remote.name, exc)
                    continue
                remote.render_ms = (time.perf_counter() - now) * 1000
                remote.frames_rendered += 1
                # Read again now the frame is actually on screen: this is the
                # error a viewer would see, not the one we aimed for.
                shown = remote.av_sync.playhead_t_ms()
                if shown is not None:
                    remote.sync_drift_ms = P.diff_t_ms(pkt.t_ms, int(shown))
            if not work:
                time.sleep(0.003)

    def _render_self(self, last_render: dict, min_period: float) -> bool:
        """One turn for your own avatar. Not paced to audio: there is none to
        wait for locally, so it simply shows the newest vector you sent."""
        if not self.self_preview or self.self_renderer is None:
            return False
        now = time.perf_counter()
        if now - last_render.get("", 0.0) < min_period:
            return False
        payload = self.self_motion.take()
        if payload is None:
            return False
        last_render[""] = now
        self._self_due_count += 1
        if self._self_due_count % self.decode_every != 0:
            return True          # tile keeps showing self_renderer.last_frame_bgr
        try:
            self.self_renderer.render(P.unpack_motion(payload))
        except Exception as exc:
            log.debug("self render failed: %s", exc)
            return True
        self._self_renders.add(0)                    # counted; no bytes to add
        return True

    def _new_renderer(self, rgb: np.ndarray) -> AvatarRenderer:
        """A renderer for `rgb` with this client's motion settings."""
        smoothing = (KeypointSmoother(self.args.smooth_min_cutoff, self.args.smooth_beta)
                     if self.args.smooth else None)
        return AvatarRenderer(self.engine, rgb, self.args.driving_multiplier,
                              smoothing=smoothing,
                              jacobian_blend=self.args.jacobian_blend,
                              jacobian_max_stretch=self.args.jacobian_max_stretch or None,
                              segmenter=self.args.segmenter if self.fix_background else None)

    def toggle_background_fix(self):
        """Turn the still background (and so person segmentation) on or off."""
        self.fix_background = not self.fix_background
        ui.save_prefs(fix_background=self.fix_background)   # remembered next time
        self._notices.put("Background fix on" if self.fix_background
                          else "Background fix off")
        # Off the UI thread: turning it on may have to segment every portrait.
        threading.Thread(target=self._apply_background_fix, daemon=True).start()

    def _apply_background_fix(self):
        """Bring every renderer in line with the current setting."""
        renderers = [self.self_renderer] + [r.renderer for r in list(self.remotes.values())]
        failed = False
        for renderer in renderers:
            if renderer is None:
                continue
            try:
                failed |= not renderer.set_background_fix(self.fix_background,
                                                          self.args.segmenter)
            except Exception as exc:
                log.warning("background fix failed: %s", exc)
                failed = True
        if failed:
            self._notices.put("Background fix unavailable for a portrait — see the log")

    def _catch_up_background(self, renderer: AvatarRenderer):
        if renderer.fix_background != self.fix_background:
            self._apply_background_fix()

    def _build_self_renderer(self) -> bool:
        """Pay the one-time F/W setup for your own portrait (~2 s on a GPU)."""
        try:
            with self._avatar_lock:         # not while the portrait is being changed
                self.self_renderer = self._new_renderer(self.avatar_rgb)
        except Exception as exc:
            self._notices.put(f"Can't preview your avatar: {exc}")
            log.warning("self preview unavailable: %s", exc)
            return False
        finally:
            self._self_building = False
        self.self_preview = True
        self._catch_up_background(self.self_renderer)
        return True

    def set_self_preview(self, enabled: bool):
        """Turn rendering of your own avatar on or off mid-call."""
        if not enabled:
            self.self_preview = False
            self.self_motion.take()                 # drop anything still queued
            self._notices.put("Self preview off — your camera is shown instead")
        elif self.self_renderer is not None:
            self.self_preview = True
            self._notices.put("Self preview on")
        elif not self._self_building:
            self._self_building = True
            self._notices.put("Preparing your avatar preview…")

            def build():
                if self._build_self_renderer():
                    self._notices.put("Self preview on")
            threading.Thread(target=build, daemon=True).start()

    # ── changing your portrait ───────────────────────────────────────────────

    def change_avatar(self, path: str):
        """Switch to another portrait mid-call. Returns at once; the work runs
        on its own thread and reports back through a toast."""
        if self._avatar_changing:
            self._notices.put("Still preparing the previous image…")
            return
        self._avatar_changing = True
        self._notices.put("Preparing your new image…")
        threading.Thread(target=self._change_avatar, args=(path,), daemon=True).start()

    def _change_avatar(self, path: str):
        try:
            with self._avatar_lock:
                with self.engine.lock:      # the face finder is shared with capture
                    rgb = load_avatar_rgb(path)
                jpeg = encode_avatar_jpeg(rgb, quality=self.args.avatar_quality)
                previous = self.self_renderer
                if previous is not None:
                    renderer = self._new_renderer(rgb)
                    renderer.inherit_reference(previous)
                    self.self_renderer = renderer
                    self._catch_up_background(renderer)
                self.avatar_rgb, self.args.avatar = rgb, path
                # Peers belong to the event loop, so the hand-over happens there.
                if self.loop is not None:
                    self.loop.call_soon_threadsafe(self._publish_avatar, jpeg)
                else:
                    self.avatar_jpeg = jpeg
        except Exception as exc:
            log.warning("could not change the avatar to %s: %s", path, exc)
            self._notices.put(f"Couldn't change the image: {exc}")
        else:
            ui.save_prefs(avatar=path)      # the lobby offers it next time
            print(f"  avatar: {path}  ({len(jpeg) / 1024:.0f} KiB on the wire)")
            self._notices.put("Image changed")
        finally:
            self._avatar_changing = False

    def _publish_avatar(self, jpeg: bytes):
        """Event-loop thread: make `jpeg` the portrait and send it to the room.
        Anyone whose channels are not open yet gets it from `_greet`."""
        self.avatar_jpeg = jpeg
        self._avatar_id = (self._avatar_id + 1) & 0xFF
        for peer in list(self.peers.values()):
            _swallow(peer.send_avatar, self._avatar_id, jpeg)

    def _build_renderer(self, remote: RemoteState, jpeg: bytes):
        """Off-loop: decode the peer's portrait and pay the one-time F/W setup."""
        try:
            rgb = decode_avatar_jpeg(jpeg)
            renderer = self._new_renderer(rgb)
        except Exception as exc:
            remote.status = f"avatar failed: {exc}"
            log.warning("[%s] %s", remote.name, remote.status)
            return
        previous = remote.renderer
        if previous is not None:            # they changed their portrait mid-call
            renderer.inherit_reference(previous)
        with self._lock:
            if remote.avatar_jpeg is not jpeg:
                return                      # an even newer portrait has arrived
            remote.renderer = renderer
            remote.status = ""
        self._catch_up_background(renderer)
        log.info("[%s] avatar ready", remote.name)

    # ── peer lifecycle ───────────────────────────────────────────────────────

    def _attach_handlers(self, peer: NeuralPeer):
        remote = self.remotes.setdefault(
            peer.peer_id, RemoteState(peer.peer_id, peer.name))

        def on_motion(pid, pkt):
            r = self.remotes.get(pid)
            if r is None:
                return
            if r.last_seq >= 0:
                gap = (pkt.seq - r.last_seq) & 0xFFFF
                if 1 < gap < 1000:
                    r.lost += gap - 1
            r.last_seq = pkt.seq
            r.last_motion_at = time.perf_counter()
            r.pending_motion.put(pkt)

        def on_avatar(pid, data):
            r = self.remotes.get(pid)
            if r is None:
                return
            with self._lock:
                r.avatar_jpeg = data
            r.status = "building avatar…"
            threading.Thread(target=self._build_renderer, args=(r, data),
                             daemon=True).start()

        def on_ctrl(pid, msg):
            r = self.remotes.get(pid)
            if r is None:
                return
            if msg.get("type") == "hello":
                r.name = msg.get("name", r.name)
                log.info("[%s] hello (%s)", r.name, msg.get("client", "?"))
            elif msg.get("type") == "bye":
                r.status = "left"

        def on_state(pid, state):
            r = self.remotes.get(pid)
            if r is None:
                return
            if state == "connected":
                if r.renderer is None:
                    r.status = "opening channels…"
            elif state in ("failed", "closed", "disconnected"):
                r.status = state

        def on_open(pid):
            r = self.remotes.get(pid)
            if r is not None and r.renderer is None:
                r.status = "waiting for avatar…"
            self._greet(pid)

        peer.on_motion = on_motion
        peer.on_avatar = on_avatar
        peer.on_ctrl = on_ctrl
        peer.on_state = on_state
        peer.on_open = on_open
        return remote

    def _greet(self, peer_id: str, attempt: int = 0):
        """Send our name and portrait, once the channels can actually carry them.

        The avatar goes out only here and when you change it, so a send that
        lands before the channel opens is not a dropped frame — it is a
        participant who stays a grey tile for the rest of the call. Hence the
        retry.
        """
        peer = self.peers.get(peer_id)
        if peer is None or peer.closed:
            return
        if peer.ctrl.readyState != "open" or peer.blob.readyState != "open":
            if attempt >= 40:                       # ~20 s
                r = self.remotes.get(peer_id)
                if r is not None:
                    r.status = "channels never opened"
                log.warning("[%s] giving up on the greeting: ctrl=%s blob=%s",
                            peer.name, peer.ctrl.readyState, peer.blob.readyState)
            elif self.loop is not None:
                self.loop.call_later(0.5, self._greet, peer_id, attempt + 1)
            return
        peer.send_ctrl({"type": "hello", "name": self.args.name,
                        "client": "fomm-neural-conf",
                        "audio": "opus-relay"})
        peer.send_avatar(self._avatar_id, self.avatar_jpeg)
        log.info("[%s] sent hello + avatar (%.0f KiB)",
                 peer.name, len(self.avatar_jpeg) / 1024)

    async def _add_peer(self, peer_id: str, name: str, is_offerer: bool):
        if peer_id in self.peers:
            return self.peers[peer_id]
        peer = NeuralPeer(peer_id, name, is_offerer, self.signaling.signal,
                          ice_servers=self.ice_servers)
        self.peers[peer_id] = peer
        self._attach_handlers(peer)
        if is_offerer:
            await peer.start_offer()
        return peer

    async def _remove_peer(self, peer_id: str):
        peer = self.peers.pop(peer_id, None)
        remote = self.remotes.pop(peer_id, None)
        if self.speaker is not None:
            self.speaker.drop(peer_id)
        if peer is not None:
            await peer.close()

    # ── asyncio side ─────────────────────────────────────────────────────────

    async def _async_main(self):
        self.loop = asyncio.get_running_loop()
        url = self.args.signaling
        self.signaling = SignalingClient(url, self.args.room, self.args.name)

        async def on_peers(peers):
            print(f"Joined room '{self.args.room}' as {self.args.name} "
                  f"({len(peers)} already present)")
            if self.relay is not None and self.relay.loop is None:
                # Our signaling id is also our audio id, so the other side can tie
                # a voice from the server to the WebRTC peer whose video it matches.
                self.relay.attach(self.loop, self.signaling.peer_id)
                self._relay_task = asyncio.create_task(self.relay.run())
            for p in peers:
                await self._add_peer(p["id"], p["name"], is_offerer=True)

        async def on_peer_joined(p):
            print(f"{p['name']} joined")
            await self._add_peer(p["id"], p["name"], is_offerer=False)

        async def on_peer_left(pid):
            name = self.remotes[pid].name if pid in self.remotes else pid
            print(f"{name} left")
            await self._remove_peer(pid)

        async def on_signal(src, data):
            peer = self.peers.get(src)
            if peer is None:
                peer = await self._add_peer(src, src, is_offerer=False)
            await peer.handle_signal(data)

        self.signaling.on_peers = on_peers
        self.signaling.on_peer_joined = on_peer_joined
        self.signaling.on_peer_left = on_peer_left
        self.signaling.on_signal = on_signal

        await self.signaling.connect()
        runner = asyncio.create_task(self.signaling.run())
        while self.running:
            await asyncio.sleep(0.1)
        runner.cancel()

        if self.relay is not None:
            await self.relay.close()
            if self._relay_task is not None:
                self._relay_task.cancel()
        for pid in list(self.peers):
            await self._remove_peer(pid)
        await self.signaling.close()

    # ── UI (main thread) ─────────────────────────────────────────────────────

    def ui_loop(self):
        """Run the call window on the main thread until the user leaves."""
        ref_kbps = ui.h264_reference_kbps(self.args.width, self.args.height, self.args.fps)
        win: Optional[ui.CallWindow] = None

        def refresh() -> Optional[ui.CallState]:
            if not self.running:
                win.close()
                return None
            tiles = [self._self_tile()]
            for remote in list(self.remotes.values()):
                tiles.append(self._remote_tile(remote))
            tx_v, tx_a = self._tx_video.kbps(), self._tx_audio.kbps()
            header = (f"TX per stream: video {tx_v:.1f} kbps + audio {tx_a:.1f} kbps    "
                      f"(H.264 at {self.args.width}x{self.args.height} would need "
                      f"~{ref_kbps:.0f} kbps)")
            while not self._notices.empty():
                win.toast(self._notices.get_nowait())
            return ui.CallState(tiles, header, self._controls())

        def on_action(action: str):
            if action == "leave":
                self.running = False
                win.close()
            elif action == "recalibrate":
                self._calibrate_next = True
                self.encoder.reset_tracking()
                for r in self.remotes.values():
                    if r.renderer is not None:
                        r.renderer.reset_reference()
                if self.self_renderer is not None:
                    # Its calibrate packet may be overwritten in the one-deep
                    # slot before it renders, so reset directly as well.
                    self.self_renderer.reset_reference()
                win.toast("Re-calibrating neutral pose")
                print("Re-calibrating neutral pose.")
            elif action == "change_image":
                path = win.choose_image(os.path.dirname(os.path.abspath(self.args.avatar)))
                if path and self.running:
                    self.change_avatar(path)
            elif action == "preview":
                self.set_self_preview(not self.self_preview)
            elif action == "decode_every":
                self.cycle_decode_every()
            elif action == "background":
                self.toggle_background_fix()
            elif action == "selfview":
                self.self_view = "camera" if self.self_view == "avatar" else "avatar"
                win.toast("Showing your camera" if self.self_view == "camera"
                          else "Showing your generated avatar")
            elif action == "snapshot":
                path = f"conference_{int(time.time())}.png"
                if win.snapshot(path):
                    win.toast(f"Saved {path}")
                    print(f"Saved {path}")
                else:
                    win.toast("Could not save the snapshot")

        win = ui.CallWindow(WINDOW_TITLE, self.args.room, self.args.tile, refresh, on_action)
        win.toast(f"Joined '{self.args.room}' — press R while facing the camera "
                  "to calibrate", 4.0)
        ui.exec_window(win)

    def _controls(self) -> list:
        on = self.self_preview
        label = "Preparing…" if self._self_building else f"Self preview: {'on' if on else 'off'}"
        toggle = ui.Control("P", label, "preview", "toggle_on" if on else "default")
        controls = [toggle] + ([ui.SELF_VIEW_CONTROL] if on else [])
        render_label = ("Render: full rate" if self.decode_every == 1
                       else f"Render: 1/{self.decode_every} rate")
        controls.append(ui.Control("D", render_label, "decode_every",
                                   "toggle_on" if self.decode_every > 1 else "default"))
        controls.append(ui.Control(
            "B", f"Background fix: {'on' if self.fix_background else 'off'}", "background",
            "toggle_on" if self.fix_background else "default"))
        controls.append(ui.Control(
            "I", "Changing image…" if self._avatar_changing else "Change image",
            "change_image"))
        return controls + ui.CALL_CONTROLS

    def _self_tile(self) -> ui.Tile:
        slot = self.self_slot.peek()
        status, camera = slot if slot else ("waiting", None)
        renderer = self.self_renderer if self.self_preview else None
        generated = None
        if renderer is not None:
            # With no face to drive it, the avatar goes back to the reference image.
            generated = (renderer.source_bgr_256 if status == "noface"
                         else renderer.last_frame_bgr)

        # Derived from the same meter as the bitrate, so the two always agree —
        # frames dropped for a missing face show up in both.
        subtitle = (f"{self._tx_video.pps():.1f} fps sent   "
                    f"extract {self._extract_ms:.0f} ms")
        if renderer is not None:
            subtitle += f"   self render {self._self_renders.pps():.1f} fps"

        if self.self_view == "avatar" and generated is not None:
            image, inset = generated, camera
            badge, inset_label = "Generated · what others see", "camera"
        else:
            image, inset = camera, generated
            badge, inset_label = ("Camera" if renderer is not None
                                  else "Camera · self preview off"), "generated"
        if image is None:
            image, inset = inset, None
        badge_color = ui.ACCENT
        if status == "noface":
            badge, badge_color = "No face detected · not sending", ui.RED

        return ui.Tile(
            title=f"{self.args.name} (you)",
            image=image,
            subtitle=subtitle,
            status="starting camera…",
            accent=ui.GREEN if status == "ok" else ui.RED,
            inset=inset,
            inset_label=inset_label,
            badge=badge if image is not None else "",
            badge_color=badge_color,
        )

    def _remote_tile(self, remote: RemoteState) -> ui.Tile:
        peer = self.peers.get(remote.peer_id)
        renderer = remote.renderer
        image = renderer.last_frame_bgr if renderer is not None else None
        idle = (renderer is not None and remote.last_motion_at > 0
                and time.perf_counter() - remote.last_motion_at > NO_MOTION_TIMEOUT_S)
        if idle:
            image = renderer.source_bgr_256

        if peer is not None:
            v_kbps, a_kbps = peer.stats_rx.kbps()
            have_sync = remote.av_sync.playhead_t_ms() is not None
            sync = f"{remote.sync_drift_ms:+.0f} ms" if have_sync else "n/a"
            subtitle = (f"video {v_kbps:.1f} kbps   audio {a_kbps:.1f} kbps   "
                        f"render {remote.render_ms:.0f} ms   lost {remote.lost}   "
                        f"a/v sync {sync}")
            if remote.voice_translated:
                subtitle += f"   → {self.args.hear}"
        else:
            subtitle = ""
        if (remote.voice_translated and self.speaker is not None
                and self.speaker.backlog_ms(remote.peer_id) > 0):
            remote.captions.keep_alive()
        return ui.Tile(title=remote.name, image=image, subtitle=subtitle,
                       badge="No face · reference image" if idle else "",
                       badge_color=ui.RED,
                       caption=remote.captions.text(),
                       status=remote.status or "waiting…",
                       accent=ui.GREEN if remote.renderer is not None else ui.AMBER)

    # ── run ──────────────────────────────────────────────────────────────────

    def run(self):
        thread = threading.Thread(
            target=lambda: asyncio.run(self._async_main()), daemon=True)
        thread.start()
        self.start_workers()
        try:
            self.ui_loop()
        finally:
            self.running = False
            thread.join(timeout=5.0)
            if self.camera is not None:
                self.camera.close()
            if self.mic is not None:
                self.mic.close()
            if self.speaker is not None:
                self.speaker.close()
            print("Left the room.")


def _ice_servers(args):
    """STUN URLs plus any TURN relay, which needs credentials alongside its URL.

    On a network with client isolation — most campus and guest wifi — neither
    host nor server-reflexive candidates are reachable and the call only works
    through a relay, so TURN is not an exotic fallback there but the only path.
    """
    servers = [RTCIceServer(urls=u) for u in (args.stun or [])]
    for url in (args.turn or []):
        if not args.turn_user or not args.turn_pass:
            log.warning("TURN server %s given without --turn-user/--turn-pass; "
                        "almost every relay rejects anonymous allocations", url)
        servers.append(RTCIceServer(urls=url, username=args.turn_user,
                                    credential=args.turn_pass))
    return build_ice_servers(servers)


def _describe_ice(servers) -> str:
    if not servers:
        return "none (host candidates only — same-subnet, no isolation)"
    parts = []
    for s in servers:
        urls = s.urls if isinstance(s.urls, str) else ", ".join(s.urls)
        parts.append(f"{urls}{' (auth)' if s.username else ''}")
    return "; ".join(parts)


def _swallow(fn, *a):
    try:
        fn(*a)
    except Exception as exc:
        log.debug("send failed: %s", exc)


def _default_name() -> str:
    return os.environ.get("USERNAME") or os.environ.get("USER") or "guest"


def _lang_code(value: str) -> str:
    """A language code from the command line; "" means original voices."""
    code = value.strip().lower()
    return "" if code in ("original", "off", "none") else code


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Neural web conference: First Order Motion Model keypoints + Opus over aiortc",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--avatar", "-a",
                   help="Portrait image that represents you (omit to open the lobby)")
    p.add_argument("--name", "-n", default=None,
                   help="Display name (default: last one used, else $USERNAME)")
    p.add_argument("--room", "-r", default=None, help="Room to join (default: demo)")
    p.add_argument("--signaling", default=None,
                   help=f"Signaling websocket URL (default: {DEFAULT_SIGNALING})")
    p.add_argument("--lobby", action="store_true",
                   help="Always show the lobby, even when --avatar is given")
    p.add_argument("--stun", nargs="*", default=[DEFAULT_STUN],
                   help="STUN URLs (pass with no values to disable)")
    p.add_argument("--turn", nargs="*", default=[],
                   help="TURN relay URLs, e.g. turn:host:3478 or turns:host:5349 "
                        "(needed on networks with client isolation)")
    p.add_argument("--turn-user", default=os.environ.get("TURN_USER"),
                   help="TURN username (or set TURN_USER)")
    p.add_argument("--turn-pass", default=os.environ.get("TURN_PASS"),
                   help="TURN password (or set TURN_PASS)")

    g = p.add_argument_group("video")
    g.add_argument("--camera", "-c", type=int, default=0,
                   help="Camera index, or -1 to run without one (no video sent or "
                        "shown for you; useful for a second, listen-only client on "
                        "a machine with only one camera)")
    g.add_argument("--width", type=int, default=640)
    g.add_argument("--height", type=int, default=480)
    g.add_argument("--fps", type=int, default=20, help="Motion vectors sent per second")
    g.add_argument("--det-interval", type=int, default=30,
                   help="Full InsightFace detection every N frames; landmark tracking "
                        "between. Without insightface installed, the Haar fallback "
                        "detects every frame regardless")
    g.add_argument("--no-crop", action="store_true",
                   help="Skip face detection (fastest; needs the face to fill the frame)")
    g.add_argument("--driving-multiplier", type=float, default=1.0)
    g.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="One-Euro filter the keypoints you receive before rendering: "
                        "removes the face's frame-to-frame tremble (default: on)")
    g.add_argument("--smooth-min-cutoff", type=float, default=SMOOTH_MIN_CUTOFF,
                   help="Smoothing of a still face, in Hz: lower is steadier but lags more "
                        f"(default: {SMOOTH_MIN_CUTOFF})")
    g.add_argument("--smooth-beta", type=float, default=SMOOTH_BETA,
                   help="How fast smoothing lets go as the face moves: higher keeps quick "
                        f"motion such as lips crisper, lower is steadier (default: {SMOOTH_BETA})")
    g.add_argument("--jacobian-blend", type=float, default=JACOBIAN_BLEND,
                   help="Share of each keypoint's local deformation kept, the rest pulled "
                        "to none: lower smears and tears less on head turns, 1 = untouched "
                        f"(default: {JACOBIAN_BLEND})")
    g.add_argument("--jacobian-max-stretch", type=float, default=JACOBIAN_MAX_STRETCH,
                   help="Largest stretch or squash a keypoint's local deformation may "
                        f"have, 0 = no limit (default: {JACOBIAN_MAX_STRETCH})")
    g.add_argument("--fix-background", action=argparse.BooleanOptionalAction, default=None,
                   help="Hold the portrait's background still: only the person comes from "
                        "FOMM, over a fixed plate (needs mediapipe or rembg; toggle with B "
                        "in the call; default: on, or your last choice)")
    g.add_argument("--segmenter", choices=SEGMENTERS, default="auto",
                   help="Person segmentation for --fix-background, run once per portrait "
                        "(auto = MediaPipe, else rembg)")
    g.add_argument("--max-render-fps", type=float, default=0,
                   help="Cap the render rate per remote peer (0 = as fast as the GPU allows)")
    g.add_argument("--decode-every", type=int, default=1, choices=DECODE_EVERY_LEVELS,
                   help="Generate a new face only every N due motion packets per tile "
                        "(self-preview included); skipped turns keep showing the last "
                        "rendered frame. Frees GPU time for the rest of the room at the "
                        "cost of that tile's own update rate. Cycle with D in the call.")
    g.add_argument("--preview-self", action=argparse.BooleanOptionalAction, default=None,
                   help="Render your own avatar locally so you see what others see "
                        "(costs one extra warp+decode per frame; toggle with P in the "
                        "call; default: on, or your last lobby choice)")
    g.add_argument("--avatar-quality", type=int, default=90)
    g.add_argument("--tile", type=int, default=384, help="Tile size in the grid")
    g.add_argument("--cpu", action="store_true", help="Force FOMM onto the CPU (slow)")
    g.add_argument("--config", default=DEFAULT_CONFIG,
                   help="FOMM model config (default: config/vox-256.yaml)")
    g.add_argument("--checkpoint", default=None,
                   help="FOMM checkpoint (default: checkpoints/vox-adv-cpk.pth, else vox-cpk.pth)")

    g = p.add_argument_group("audio (Opus through the translation server)")
    g.add_argument("--no-audio", action="store_true")
    g.add_argument("--translate-server", default=None, metavar="URL",
                   help="Translation server's conference endpoint; all voice goes "
                        "through it, translated or passed on untouched "
                        f"(default: {DEFAULT_SERVER}, or your last lobby choice)")
    g.add_argument("--translate-token", default=os.environ.get("TRANSLATION_TOKEN"),
                   help="Shared secret the server requires (or set TRANSLATION_TOKEN)")
    g.add_argument("--opus-kbps", type=float, default=24.0,
                   help="Opus bitrate of the voice you send")
    g.add_argument("--voice-transport", choices=["rtc", "ws"], default="rtc",
                   help="How voice reaches the server: `rtc` = WebRTC datachannel over "
                        "UDP (falls back to the WebSocket if it can't connect), "
                        "`ws` = WebSocket only")
    g.add_argument("--input-device", type=int, default=None)
    g.add_argument("--output-device", type=int, default=None)
    g.add_argument("--list-devices", action="store_true")

    g = p.add_argument_group("translation (done by the server, per listener)")
    g.add_argument("--speaks", default=None, metavar="LANG", type=_lang_code,
                   help="Language you speak. Anyone who wants to hear it in that "
                        "same language gets your voice untouched instead of "
                        "translated (default: en, or your last lobby choice)")
    g.add_argument("--hear", "--translate", default=None, metavar="LANG",
                   type=_lang_code,
                   help="Language to hear everyone in, for the whole call (en, es, "
                        "fr, ... any language the server speaks), or `original` for "
                        "untranslated voices (default: original, or your last "
                        "lobby choice)")

    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(name)-10s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("aioice").setLevel(logging.WARNING)
    logging.getLogger("aiortc").setLevel(logging.WARNING)

    if args.list_devices:
        print(list_devices())
        return 0
    ui.ensure_app()
    if args.fix_background is None:
        args.fix_background = ui.load_prefs().get("fix_background", True)
    if args.lobby or not args.avatar:
        prefs = ui.load_prefs()
        result = ui.run_lobby(
            name=args.name or prefs.get("name") or _default_name(),
            room=args.room or "",
            avatar=args.avatar or prefs.get("avatar"),
            signaling=args.signaling or prefs.get("signaling") or DEFAULT_SIGNALING,
            camera=args.camera,
            examples_dir=EXAMPLES_DIR,
            translate_server=(args.translate_server or prefs.get("translate_server")
                              or DEFAULT_SERVER),
            speaks=args.speaks or prefs.get("speaks") or "en",
            # "" is a real choice (original voices), so only None falls through.
            hear=args.hear if args.hear is not None else prefs.get("hear", ""),
            preview_self=(args.preview_self if args.preview_self is not None
                          else prefs.get("preview_self", True)))
        if result is None:
            print("Lobby closed; not joining.")
            return 0
        args.name, args.room = result.name, result.room
        args.avatar, args.signaling = result.avatar, result.signaling
        args.preview_self = result.preview_self
        args.translate_server = result.translate_server
        args.speaks, args.hear = result.speaks, result.hear
        ui.save_prefs(name=result.name, avatar=result.avatar,
                      signaling=result.signaling, room=result.room,
                      preview_self=result.preview_self,
                      translate_server=result.translate_server,
                      speaks=result.speaks, hear=result.hear)
        print(f"{'Creating' if result.created else 'Joining'} room '{args.room}' "
              f"as {args.name}")

    args.name = args.name or _default_name()
    args.room = args.room or "demo"
    args.signaling = args.signaling or DEFAULT_SIGNALING
    args.translate_server = args.translate_server or DEFAULT_SERVER
    args.speaks = args.speaks or "en"
    args.hear = args.hear or ""
    if args.preview_self is None:
        args.preview_self = True
    if not os.path.exists(args.avatar):
        print(f"error: avatar not found: {args.avatar}", file=sys.stderr)
        return 2

    # Model loading takes seconds; it runs on a worker thread behind a loading
    # window so the GUI stays responsive (and closable) meanwhile.
    try:
        app = ui.run_with_loading(WINDOW_TITLE, "Loading First Order Model…",
                                  f"Joining '{args.room}' as {args.name}",
                                  lambda: ConferenceApp(args))
    except KeyboardInterrupt:
        print("Cancelled while loading.")
        return 130
    except Exception as exc:
        log.exception("could not start the call")
        ui.show_error("Could not start the call", str(exc))
        return 1
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
