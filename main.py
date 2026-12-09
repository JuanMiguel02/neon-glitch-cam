import time
import cv2
import numpy as np
import config
from detector import FaceTracker
from effects import(
    apply_cyber_eyes, 
    apply_neon_glow,
    draw_glitch_mask,
    get_face_metrics
)

def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened:
        raise RuntimeError("Could not open the camera")

    tracker = FaceTracker(config.MODEL_PATH, num_faces=1)
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            original_frame = frame.copy()
            height, width, _ = frame.shape
            timestamp_ms = int(time.perf_counter() * 1000)

            faces = tracker.detect(frame, timestamp_ms)

            if faces:
                combinend_iris_mask = np.zeros((height, width), dtype=np.uint8)

                for face in faces:
                    x_min, y_min, x_max, y_max, angle = get_face_metrics(face, width, height)
                    draw_glitch_mask(frame, (x_min, y_min, x_max, y_max), frame_count, angle)
                    visible_iris = apply_cyber_eyes(frame, original_frame, face, width, height)
                    combinend_iris_mask = cv2.bitwise_or(combinend_iris_mask, visible_iris)

                frame = apply_neon_glow(frame, combinend_iris_mask)

            cv2.imshow("D's mask", frame)
            frame_count += 1

            if cv2.waitKey(1) &0xFF == ord("q"):
                break     

    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()        

if __name__ == "__main__":
    main()