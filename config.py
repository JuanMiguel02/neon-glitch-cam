"""Model asset path and tunable landmark/effect parameters for VisionArt."""

from pathlib import Path

# MediaPipe Face Landmarker task model, resolved relative to the project root.
MODEL_PATH = str(Path("face_landmarker.task"))

# Face Mesh landmark indices used to outline each eye and locate both irises.
LEFT_EYE_CONTOUR =  [33, 246, 161, 160, 159, 157, 173, 133, 155, 154, 154, 145, 144, 163, 7]
RIGHT_EYE_CONTOUR = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]

LEFT_IRIS = (468, 469)
RIGHT_IRIS = (473, 474)
FACE_BOUNDS = {"left": 127, "right": 356, "top": 10, "bottom": 2}
ROLL_POINTS = (33, 263)

# Effect tuning: glitch cadence/probability, eye scaling, and glow appearance.
SEED_INTERVAL = 5
GLITCH_PROB = 0.45
IRIS_SCALE = 0.75
PUPIL_SCALE =  0.40
GLOW_KERNEL = (7, 7)
GLOW_WEIGHT = 1.2

