"""Run the real-time Cyberpunk-inspired webcam filter and user interface."""

import time
import cv2
import numpy as np
import config
from detector import FaceTracker
from effects import(
    apply_cyber_eyes, 
    apply_neon_glow,
    draw_glitch_mask,
    get_face_metrics,
    draw_ui_controls,
    get_ui_boxes
)
from recorder import MediaRecorder

def is_inside(x: int, y:int, box: tuple[int, int, int, int]) -> bool:
    """Return whether the point ``(x, y)`` is inside an inclusive rectangle."""
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]

def main() -> None:
    """Open the webcam, process frames, and handle preview-window controls."""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError("Could not open the camera")

    tracker = FaceTracker(config.MODEL_PATH, num_faces=1)
    recorder = MediaRecorder()
    
    window_name = "Cyberpunk Edgerunners Filter"
    cv2.namedWindow(window_name)

    ui_action = {"photo": False, "toggle_rec": False}
    flash_alpha = 0.0
    frame_size = {"width": 640, "height":480}
    frame_count = 0

    def on_mouse(event, x, y, flags, param):
      """Translate preview-window clicks into photo/recording actions."""
      if event == cv2.EVENT_LBUTTONDOWN:
         btn_photo, btn_rec = get_ui_boxes(frame_size["width"], frame_size["height"])
         if is_inside(x, y, btn_photo):
            ui_action["photo"] = True
         elif is_inside(x, y, btn_rec):
            ui_action["toggle_rec"] = True
    
    cv2.setMouseCallback(window_name, on_mouse)

    try:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            original_frame = frame.copy()
            height, width, _ = frame.shape
            frame_size["width"] = width
            frame_size["height"] = height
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

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s") or ui_action["photo"]:
                saved_path = recorder.take_photo(frame)
                print(f"Photo saved in {saved_path}")
                flash_alpha = 0.6
                ui_action["photo"] = False
            
            if key == ord("r") or ui_action["toggle_rec"]:
                recording = recorder.toggle_recording(width, height, fps=30)
                print("Recording...") if recording else print("Recording stopped")
                ui_action["toggle_rec"] = False
            
            recorder.write_frame(frame)
            
            display_frame = frame.copy()
            draw_ui_controls(display_frame, recorder.is_recording, flash_alpha)
            flash_alpha = max(0.0, flash_alpha - 0.15)
            
            cv2.imshow(window_name, display_frame)
            frame_count += 1

            if key == ord("q"):
                break     

    finally:
        recorder.stop_recording()     
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()   

if __name__ == "__main__":
    main()