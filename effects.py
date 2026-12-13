"""Rendering helpers for the glitch mask, cybernetic eyes, and preview UI."""

import math
import random
import cv2
import numpy as np
import config

def get_polygons_eye(face, index: list[int], width: int, heigth: int) -> np.array :
  """Convert normalized face landmarks to an integer eye-outline polygon.

  Args:
    face: MediaPipe landmarks for one detected face.
    index: Landmark indices that define the outline.
    width: Frame width in pixels.
    heigth: Frame height in pixels.

  Returns:
    An ``(N, 2)`` NumPy array of pixel coordinates.
  """
  return np.array([(int(face[idx].x * width), int(face[idx].y * heigth)) for idx in index], dtype=np.int32)

def get_face_metrics(face, width: int, height: int) -> tuple[int, int, int, int, float]:
  """Estimate the face rectangle and roll angle from configured landmarks.

  Returns:
    ``(x_min, y_min, x_max, y_max, angle_degrees)`` in frame coordinates.
  """
  b = config.FACE_BOUNDS
  x_min = int(face[b["left"]].x * width - 20)
  x_max = int(face[b["right"]].x * width + 20)
  y_min = int(face[b["top"]].y * height)
  y_max = int(face[b["bottom"]].y * height)

  idx_l, idx_r = config.ROLL_POINTS
  dx = (face[idx_r].x - face[idx_l].x) * width
  dy = (face[idx_r].x - face[idx_l].y) * height
  angle = math.degrees(math.atan2(dy, dx))

  return x_min, y_min, x_max, y_max, angle

def draw_glitch_mask(frame: np.ndarray, bounds: tuple[int, int, int, int], frame_count: int, angle: float) -> None:
   """Draw a rotated censor mask and deterministic block fragments in place.

   Args:
     frame: BGR image to modify.
     bounds: Face rectangle as ``(x_min, y_min, x_max, y_max)``.
     frame_count: Current frame index; controls when the glitch pattern changes.
     angle: Face roll angle in degrees.
   """
   x_min, y_min, x_max, y_max = bounds
   block_size = max((x_max - x_min) // 10, 1)
   center = ((x_min + x_max ) / 2.0, (y_min + y_max) / 2.0)
   M = cv2.getRotationMatrix2D(center, -angle, 1.0)

   def draw_rotated_box(x1: int, y1: int, x2: int, y2: int):
      pts = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
      rotated_pts = cv2.transform(pts, M).astype(np.int32)
      cv2.fillPoly(frame, rotated_pts, (0, 0, 0))
   
   draw_rotated_box(x_min, y_min, x_max, y_max)
   random.seed(frame_count // config.SEED_INTERVAL)
 
   for x in range(x_min, x_max, block_size):
     x_end = min(x + block_size, x_max)

     if random.random() < 0.45:
       draw_rotated_box(x, y_min - block_size, x_end, y_min)

     if random.random() < 0.45: 
       draw_rotated_box(x, y_max, x_end, y_max + block_size)

   for y in range(y_min, y_max, block_size):
     y_end = min(y + block_size, y_max)
       
     if random.random() < 0.45:
        draw_rotated_box(x_min - block_size, y, x_min, y_end)
       
     if random.random() < 0.45: 
        draw_rotated_box(x_max, y, x_max + block_size, y_end)

def apply_cyber_eyes(frame: np.ndarray, original_frame: np.ndarray, face, width: int, height: int) -> np.ndarray:
  """Apply the pale-face/red-eye treatment and return the visible iris mask.

  ``frame`` is modified in place; ``original_frame`` supplies source colors so
  the effect does not compound across successive drawing operations.
  """
  face_mask = np.zeros((height, width), dtype=np.uint8)
  eyes_mask = np.zeros((height, width), dtype=np.uint8)

  left_poly = get_polygons_eye(face, config.LEFT_EYE_CONTOUR, width, height)
  right_poly = get_polygons_eye(face, config.RIGHT_EYE_CONTOUR, width, height)
  cv2.fillPoly(face_mask, [left_poly, right_poly], 255)

  iris_data = []
  for center_idx, edge_idx in (config.LEFT_IRIS, config.RIGHT_IRIS):
     cx = int(face[center_idx].x * width)
     cy = int(face[center_idx].y * height)
     ex = int(face[edge_idx].x * width)
     ey = int(face[edge_idx].y * height) 
     radius = max(int(math.hypot(ex -cx, ey - cy) * config.IRIS_SCALE), 1)
     pupil_radius = max(int(radius * config.PUPIL_SCALE), 1)    
     iris_data.append((cx, cy, radius, pupil_radius))

     cv2.circle(eyes_mask, (cx, cy), radius, 255, -1)
     cv2.circle(eyes_mask, (cx, cy), pupil_radius, 0, -1)

  visible_eyes_mask = cv2.bitwise_and(eyes_mask, face_mask)

  for cx, cy, radius, _ in iris_data:
    cv2.circle(face_mask, (cx, cy), radius + 1, 0, -1)

  white_pixels = original_frame[face_mask == 255].astype(np.int16) * 1.3 + 35
  red_pixels = original_frame[visible_eyes_mask == 255]. astype(np.int16)
  red_pixels[:, 0] = red_pixels[:, 0] * 0.3
  red_pixels[:, 1] = red_pixels[:, 1] * 0.3
  red_pixels[:, 2] = red_pixels[:, 2] * 1.4 + 35
   
  frame[face_mask == 255] = np.clip(white_pixels, 0, 255).astype(np.uint8)
  frame[visible_eyes_mask == 255] = np.clip(red_pixels, 0, 255).astype(np.uint8)

  return visible_eyes_mask

def apply_neon_glow(frame: np.ndarray, combined_iris_mask: np.ndarray) -> np.ndarray:
  """Return a frame with a blurred glow blended around the selected eye pixels.

  Args:
    frame: BGR image containing the already-rendered eye effect.
    combined_iris_mask: Single-channel mask of eye pixels to glow.
  """
  glow_layer = np.zeros_like(frame)
  glow_layer[combined_iris_mask == 255] = frame[combined_iris_mask == 255]
  glow_layer = cv2.GaussianBlur(glow_layer, config.GLOW_KERNEL, 0)
  return cv2.addWeighted(frame, 1.0, glow_layer, config.GLOW_WEIGHT, 0)

def get_ui_boxes(width: int, height: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
  """Calculate the photo and recording button rectangles for a frame size.

  Returns:
    A pair of ``(x_min, y_min, x_max, y_max)`` rectangles: photo, then record.
  """
  margin_x = int(width * 0.02)
  margin_y = int(height * 0.03)
  btn_w = int(width * 0.14)
  btn_h = int(height * 0.06)
  gap = int(width * 0.015)

  btn_photo = (margin_x, margin_y, margin_x + btn_w, margin_y + btn_h)
  btn_rec = (margin_x + btn_w + gap, margin_y, margin_x + (btn_w * 2) + gap, margin_y + btn_h)
  return btn_photo, btn_rec

def draw_ui_controls(frame: np.ndarray, is_recording: bool, flash_alpha: float = 0.0) -> None:
  """Draw the preview controls and optional photo flash directly onto ``frame``.

  Args:
    frame: BGR preview image to modify.
    is_recording: Whether the recording button should display the STOP state.
    flash_alpha: White overlay opacity in the range from 0.0 to 1.0.
  """
  height, width = frame.shape[:2]

  if flash_alpha > 0:
    white_overlay = np.full_like(frame, 255)
    cv2.addWeighted(white_overlay, flash_alpha, frame, 1 - flash_alpha, 0, frame)

  btn_photo, btn_rec = get_ui_boxes(width, height)

  btn_h = btn_photo[3] - btn_photo[1]
  font_scale = max(btn_h / 65.0, 0.4)
  thickness = 2 if width >= 1000 else 1

  def draw_single_button(box: tuple[int, int, int, int], label: str, bg_color: tuple[int, int, int], border_color: tuple[int, int, int], text_color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, thickness)

    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_x = x1 + ((x2 - x1) - text_w) // 2
    text_y = y1 + ((y2 - y1) + text_h) // 2
    cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)

  draw_single_button(btn_photo, "[S] PHOTO", (20, 20, 20), (255, 255, 0), (255, 255, 0))

  rec_bg = (0, 0, 180) if is_recording else  (20, 20, 20)
  rec_label = "[R] STOP" if is_recording else "[R] REC"
  draw_single_button(btn_rec, rec_label, rec_bg, (0, 0, 255), (255, 255, 255))
  
