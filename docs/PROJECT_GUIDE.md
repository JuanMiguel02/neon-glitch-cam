# VisionArt Project Guide

This guide describes the current implementation in the repository. For installation and the quick-start workflow, see the [README](../README.md).

## Project concept

VisionArt is a webcam-based face filter inspired by the black censorship/glitch-mask look the project owner associates with “D” and a *Cyberpunk: Edgerunners* second-season concept, as shown in the supplied reference images. The implementation is an original real-time effect: it tracks facial landmarks, covers the face area with a fragmented black mask, recolors the eye area, and adds a glow.

This is a fan-made visual experiment, not an official adaptation or a claim about the anime's canon. Any external reference art remains the property of its respective rights holders.

## Repository layout

```text
VisionArt/
├── main.py                 # Camera loop, window, keyboard/mouse handling
├── detector.py             # MediaPipe Face Landmarker wrapper
├── effects.py              # Mask, eye, glow, and UI drawing functions
├── recorder.py             # PNG capture and video/audio recording
├── config.py               # Model path and visual-effect parameters
├── face_landmarker.task    # MediaPipe model asset required at runtime
├── requirements.txt        # Direct Python runtime dependencies
├── captures/               # Generated photos and videos (git-ignored)
└── docs/
    ├── PROJECT_GUIDE.md
    └── assets/              # Supplied visual reference images
```

## Runtime flow

1. `main.py` opens camera index `0`, requests a 1280 × 720 frame size, and mirrors each frame horizontally.
2. Each frame is passed to `FaceTracker` in `detector.py`. The detector converts BGR frames to RGB and calls MediaPipe Face Landmarker in video mode.
3. When a face is detected, `effects.py` derives a face bounding region and eye polygons from MediaPipe landmarks.
4. The project draws a rotated black mask with deterministic block-like glitch fragments, recolors the visible face/iris regions, and applies a neon glow around the eyes.
5. The preview UI is drawn, then the frame is shown. Keyboard and mouse input can save a filtered PNG or toggle recording.
6. `recorder.py` writes filtered frames to a temporary video, captures microphone samples through `sounddevice`, and uses the FFmpeg binary provided by `imageio-ffmpeg` to finalize the MP4.
7. On shutdown, an active recording is stopped, the landmarker is closed, the camera is released, and OpenCV windows are destroyed.

## Module reference

### `main.py`

Application entry point and orchestration. It owns the webcam loop, preview window, mouse callback, key handling, and cleanup. The current camera index is hard-coded as `0`.

### `detector.py`

`FaceTracker` configures `mediapipe.tasks.vision.FaceLandmarker` with `RunningMode.VIDEO`. It accepts a BGR frame plus a monotonically increasing timestamp in milliseconds and returns face landmarks. The model path is passed in from `config.py`.

### `effects.py`

Contains the rendering functions:

- `get_face_metrics`: estimates face bounds and roll angle from selected landmarks.
- `draw_glitch_mask`: draws the rotated black censor region and block fragments.
- `apply_cyber_eyes`: builds eye/iris masks and applies the stylized eye colors.
- `apply_neon_glow`: blurs the eye mask and blends the glow into the frame.
- `get_ui_boxes` / `draw_ui_controls`: calculate and draw the on-screen controls.

### `config.py`

Stores the relative MediaPipe task path, landmark indices, glitch interval/probability, eye scaling, and glow parameters. If changing the model location, update `MODEL_PATH` and keep it consistent with the working directory used to launch the app.

### `recorder.py`

`MediaRecorder` handles still images, microphone capture, temporary video/audio files, and MP4 finalization. The microphone uses the default PortAudio input device at 44.1 kHz, mono, 16-bit. Audio is encoded as AAC stereo in the final MP4 when captured. FFmpeg is run on a background non-daemon thread after the recording is stopped.

## Configuration and customization

Visual constants are centralized in `config.py`:

- `SEED_INTERVAL`: how often the glitch pattern changes across frames.
- `GLITCH_PROB`: probability of drawing a block fragment at an edge of the mask.
- `IRIS_SCALE` / `PUPIL_SCALE`: relative sizes of the iris and pupil effects.
- `GLOW_KERNEL` / `GLOW_WEIGHT`: blur size and blend strength for the eye glow.
- Landmark index lists and `FACE_BOUNDS`: facial points used to derive geometry.

The `main.py` camera width/height and camera index are currently set directly in code. The recording path and sample rate default to `captures/` and 44,100 Hz in `MediaRecorder`.

## Permissions and privacy

- Windows must permit desktop applications to access the camera for the preview to work.
- Microphone access is needed only for recording audio. Audio comes from the default input device; the program does not capture system playback.
- Processing is local to the machine. The code does not upload camera frames, recordings, or microphone data.
- The `captures/` directory is excluded by `.gitignore` because it may contain private photos and recordings. Review generated media before sharing it.

## Media compatibility notes

The recorder creates MP4 files with H.264 video (`libx264`, `yuv420p`, `avc1`) and AAC audio when a microphone track is available. `imageio-ffmpeg` supplies the FFmpeg executable; a system-wide FFmpeg install is not required. Finalization runs after stopping the recording, so a short delay before the output MP4 appears is expected.

If VLC plays an output but a Windows built-in player does not, check the Windows media components and graphics driver. On Windows N editions, install the Media Feature Pack. A player-specific decoding error does not by itself mean microphone capture failed.

## Dependency maintenance

`requirements.txt` lists direct runtime dependencies with versions used by the current Python 3.13 environment. It intentionally does not list every transitive package installed by MediaPipe. Keep only one OpenCV distribution (`opencv-contrib-python`) to avoid conflicting wheels that both install the `cv2` module.
