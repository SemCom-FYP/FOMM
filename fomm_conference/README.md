# FOMM neural conference

The same video call as LivePortrait's `webrtc_conference`, with the face model
swapped for the **First Order Motion Model**. It is a separate application:
nothing here imports from LivePortrait, and the two can run side by side (their
packet formats differ, so a FOMM client and a LivePortrait client can't join the
same call).

| | LivePortrait conference | FOMM conference |
|---|---|---|
| Sender runs | motion extractor (pose + 21 expression keypoints) | keypoint detector (10 keypoints + Jacobians) |
| Motion packet | 150 B (70 values) | **130 B** (10 × (2 position + 4 Jacobian)) |
| Receiver renders | warp + decode to 512×512 | occlusion-aware generator to **256×256** |
| Face finding | InsightFace + landmarks | InsightFace + landmarks (Haar cascade fallback) |
| Everything else | signaling, WebRTC datachannels, portrait sent once, A/V sync, Opus audio through the translation server | **identical** |

## Run

From the `first-order-model` folder (it needs `modules/` and `config/` next to it):

```bash
pip install -r fomm_conference/requirements.txt

# signaling server, once, anywhere reachable
python -m fomm_conference.signaling

# each participant
python -m fomm_conference.client --room demo --name Alice --avatar face.jpg \
    --signaling ws://<signaling-host>:8765/ws --speaks es --hear en
```

With no `--avatar` the lobby opens. The checkpoint defaults to
`checkpoints/vox-adv-cpk.pth` (else `vox-cpk.pth`); override with `--checkpoint`
and `--config`. `--cpu` works but is slow.

Check the install without a camera, mic or network:

```bash
python -m fomm_conference.selftest              # --skip codec to skip the model stage
```

## How the video works

Sender, per frame: find the face with InsightFace (full detection every
`--det-interval` frames, its 106-point landmark model following the face in
between; the `buffalo_l` weights download to `~/.insightface` on first run, and a
Haar cascade takes over with a warning if `insightface` isn't installed), crop to
a square, resize to 256×256, run FOMM's keypoint detector, send the 10 keypoint positions and their 2×2 Jacobians as a 130-byte packet.

Receiver, once per peer: crop the received portrait to 256×256 and compute its
keypoints. Per packet, FOMM's *relative* motion rule:

```
value_new    = (value_driving − value_initial) · scale + value_source
jacobian_new = jacobian_driving · inv(jacobian_initial) · jacobian_source
```

`initial` is the neutral frame: the first packet, or any packet with the
calibrate flag (**R** in the call). `scale` is the ratio of the two keypoint
convex hulls, so a small face in the portrait doesn't get a large face's motion.

The portrait is cropped around the head the same way as the webcam, because FOMM
animates a head-sized crop and is sensitive to framing differences between
source and driving. The crop is set by `FACE_MARGIN` and `FACE_LIFT` in
`fomm_codec.py`; it cannot add anything a photo has already cut off.

## Changing your portrait during a call

Press **I** (or "Change image") and pick a file. It is cropped like the first one,
sent to everyone in the room, and given to anyone who joins later. Your
calibration carries over; press **R** if the face looks distorted.

## Audio and translation

Unchanged: Opus (24 kHz, 20 ms) goes to the translation server
(`--translate-server`, or the "Translation server" field in the lobby, which is
remembered; default `ws://192.248.10.47:8770/v1/conf`), which forwards
it untouched or translates it per listener. Choose "I speak" and "I want to
hear" in the lobby (or pass `--speaks` and `--hear`); both are fixed for the
call. "Original voices" (`--hear original`, the default) turns translation off.
Every voice packet carries the sender's capture timestamp, the same clock as the
motion packets, so video renders against the voice you hear. See
`audio_relay.py` and `translation_server/src/conference.py`.

While someone is being translated for you, the translated text appears as a
caption on their tile and stays until a few seconds after their translated voice
ends. Voices you hear untranslated have no captions.

## Known limits

- FOMM renders at 256×256 and its output is softer than LivePortrait's.
- Haar detection needs a roughly frontal face; with no face for three detections
  in a row the tile shows "No face detected" and nothing is sent.
- The expression of the portrait is the "neutral" the video is relative to, so
  press **R** while facing the camera with a neutral expression for best results.
