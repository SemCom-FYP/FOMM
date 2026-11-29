# FOMM: Webcam Inference and Neural Conference

Real-time face animation with the First Order Motion Model (FOMM). A still portrait follows the face movements captured by your webcam.

- **Webcam inference** (`webcam_inference.py`): a local demo showing the webcam, the source portrait and the animated result side by side.
- **Neural conference** (`fomm_conference/`): a video call that sends a 130-byte motion packet per frame instead of video. Each receiver renders the sender's face from a portrait exchanged during call setup. See the [conference guide](fomm_conference/README.md).

## Checkpoints

Download the checkpoints from Google Drive:

**https://drive.google.com/drive/folders/1FumVbCYm9nXgMcKRUeC_p3o4a6AYb_7j?usp=sharing**

Put them in a `checkpoints/` folder in the project root:

```
checkpoints/
├── vox-adv-cpk.pth
└── vox-cpk.pth
```

The conference uses `vox-adv-cpk.pth` by default and falls back to `vox-cpk.pth`.

## Installation

Use Python 3.9 or newer. An NVIDIA GPU with CUDA is recommended; CPU inference works but is slow.

For webcam inference:

```bash
pip install torch torchvision opencv-python numpy pyyaml scipy
```

For the conference, also install:

```bash
pip install -r fomm_conference/requirements.txt
```

`requirements.txt` in the project root pins the older FOMM package versions. You don't need it for the commands above.

## Webcam inference

Run from the project root:

```bash
python webcam_inference.py --source img/s7.jpg --checkpoint checkpoints/vox-adv-cpk.pth
```

Always pass `--checkpoint`: the script's built-in default path (`vox-cpk.pth.tar`) does not match the files above.

| Option | Description |
|---|---|
| `--source`, `-s` | Source portrait image (required) |
| `--camera`, `-c` | Camera index (default: `0`) |
| `--cpu` | Run on the CPU |
| `--det_interval N` | Run face detection every N frames |
| `--decode_every N` | Run the generator every N frames |
| `--no_crop_driving` | Skip face detection and use a center crop |
| `--profile` | Print timing for each step |

**Controls:** `r` resets the reference pose. `q` or `Esc` quits.

For best results, face the camera with a neutral expression when you start or press `r`.

## Neural conference

Run from the project root.

1. Start the signaling server once, on a machine every participant can reach (default port: `8765`):

   ```bash
   python -m fomm_conference.signaling
   ```

2. Each participant starts a client:

   ```bash
   python -m fomm_conference.client --room demo --name Alice --avatar face.jpg --signaling ws://<signaling-host>:8765/ws
   ```

Without `--avatar`, the client opens a lobby where you can set up the call.

Voice goes through a separate translation server, which is not part of this folder. Use `--translate-server URL` to choose the server, or `--no-audio` to run without audio.

To check the installation without a camera, microphone or network:

```bash
python -m fomm_conference.selftest --source img/s7.jpg
```

## Project structure

```
├── webcam_inference.py   # Local webcam demo
├── fomm_conference/      # Video conference application
├── modules/              # FOMM keypoint detector and generator
├── sync_batchnorm/       # Batch normalization layers used by the model
├── config/               # Model configurations
├── checkpoints/          # Downloaded model weights
└── img/                  # Sample portraits
```

## Credits

This project builds on [First Order Motion Model for Image Animation](https://github.com/AliaksandrSiarohin/first-order-model) by Siarohin et al. (NeurIPS 2019). Check the original repository's license terms before using or sharing this code or its model weights.
