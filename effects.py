import math
import random
import cv2
import numpy as np
import config

def get_polygons_eye(face, index: list[int], width: int, heigth: int) -> np.array :
  return np.array([(int(face[idx].x * width), int(face[idx].y * heigth)) for idx in index], dtype=np.int32)

def get_face_metrics(face, width: int, height: int) -> tuple[int, int, int, int, float]:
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
  glow_layer = np.zeros_like(frame)
  glow_layer[combined_iris_mask == 255] = frame[combined_iris_mask == 255]
  glow_layer = cv2.GaussianBlur(glow_layer, config.GLOW_KERNEL, 0)
  return cv2.addWeighted(frame, 1.0, glow_layer, config.GLOW_WEIGHT, 0)
