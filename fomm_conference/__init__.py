# coding: utf-8
"""
Neural web conferencing over aiortc, with the First Order Motion Model (FOMM).

The same application as LivePortrait's webrtc_conference, with the face model
swapped. Instead of shipping pixels, every participant transmits:

  * video  — the 10 keypoints + local Jacobians FOMM's keypoint detector finds
             in each frame (a 130-byte packet), re-rendered on every receiver by
             the FOMM generator against a portrait exchanged once at call setup.
  * audio  — Opus through the translation server, translated per listener or
             passed on untouched; see audio_relay.py.

Video rides custom SCTP DataChannels, so no standard RTP codec is involved.
Run it from the first-order-model folder:

    python -m fomm_conference.client --room demo --name Alice --avatar face.jpg
"""

import os as _os

# onnxruntime / torch each ship their own Intel OpenMP runtime; on Windows the
# second one to load aborts the process. Must be set before either import.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
