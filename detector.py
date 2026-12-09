import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FaceTracker:
    def __init__(self, model_path: str, num_faces: int = 1):
        base_options = python.BaseOptions(model_asset_path = model_path)
        options = vision.FaceLandmarkerOptions(
            base_options = base_options,
            running_mode = vision.RunningMode.VIDEO,
            num_faces = num_faces
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr, timestamp_ms: int):
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data = rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        return result.face_landmarks

    def close(self):
        self._landmarker.close()