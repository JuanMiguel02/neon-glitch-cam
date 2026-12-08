import cv2
import mediapipe as mp
import time
import numpy as np
import random

def get_polygons_eye(face, index, width, heigth):
  return np.array([(int(face[idx].x * width), int(face[idx].y * heigth)) for idx in index], dtype=np.int32)

def draw_glitch_mask(frame, x_min, y_min, x_max, y_max, block_size, frame_count):
   cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 0, 0), -1)

   random.seed(frame_count // 5)
 
   for x in range(x_min, x_max, block_size):
     x_fin = min(x + block_size, x_max)

     if random.random() < 0.45:
        cv2.rectangle(frame, (x, y_min - block_size), (x_fin, y_min), (0, 0, 0), -1)

     if random.random() < 0.45: 
        cv2.rectangle(frame, (x, y_max), (x_fin, y_max +  block_size), (0, 0, 0), -1)

   for y in range(y_min, y_max, block_size):
     y_fin = min(y + block_size, y_max)
       
     if random.random() < 0.45:
        cv2.rectangle(frame, (x_min - block_size, y), (x_min, y_fin), (0, 0, 0), -1)
       
     if random.random() < 0.45: 
        cv2.rectangle(frame, (x_max, y), (x_max + block_size, y_fin), (0, 0, 0), -1)
       

BaseOptions = mp.tasks.BaseOptions
FaceLandMarker = mp.tasks.vision.FaceLandmarker
FaceLandMarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandMarkerOptions(
    base_options = BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode = VisionRunningMode.VIDEO,
    num_faces = 1
)

with FaceLandMarker.create_from_options(options) as landmarker:

    frame_count = 0
    cap = cv2.VideoCapture(0) #default camera

    #check if the video was opened successfully
    if not cap.isOpened():
        print("Error: Camera already used")
    else:
        print("Webcam accessed succesffully")

    #Read and display each frame of the video
    while True: 
        ret, frame = cap.read()
        original_frame = frame.copy()

        #index of the eyes
        left_eye = [33, 246, 161, 160, 159, 157, 173, 133, 155, 154, 154, 145, 144, 163, 7]
        right_eye = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]

        if not ret: 
            print("End of video or error occurred.")
            break

        frame_count += 1

        #Returns heigth, width, chanell (y, x, color [BGR])
        heigth, width, _ = frame.shape
        #Convert BGR (opencv) to RGB (mediapipe)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        #Create mediapipe image
        image = mp.Image(image_format = mp.ImageFormat.SRGB, data = frame_rgb)
        #Timestamp because mode video 
        timestamp = int(time.time() * 1000)
        #
        result = landmarker.detect_for_video(image, timestamp)


        if result.face_landmarks: #verify faces
            for face in result.face_landmarks: #iterate faces
              #coordentaes of the rectangle
              x_min = int(face[127].x * width + 20) #other point: 234
              x_max = int(face[356].x * width + 20) #other point: 456
              y_min = int(face[10].y * heigth)
              y_max = int(face[2].y * heigth)

              block_size = max((x_max - x_min) // 10, 1)

              #create de rectangle
              draw_glitch_mask(frame, x_min, y_min, x_max, y_max, block_size, frame_count)

              #mask for the eyes
              eyes_mask = np.zeros((heigth, width), dtype=np.uint8) #returns a new matrix with one channel
              #get the points (x, y) of the left eye
              left_points = get_polygons_eye(face, left_eye, width, heigth)
              #get the points (x, y) of the right eye
              right_points = get_polygons_eye(face, right_eye, width, heigth)

              #fill the eyes with blank
              cv2.fillPoly(eyes_mask, [left_points], 255)
              cv2.fillPoly(eyes_mask, [right_points], 255)
             #Transplant the BGR pixels from the original backing to the censored frame
              frame[eyes_mask == 255] = original_frame[eyes_mask == 255]

        #display the frame
        cv2.imshow("D's mask", cv2.flip(frame, 1))

        #wait for 1ms for key press to continue or exit if 'q' is pressed
        if cv2.waitKey(1) &0xFF == ord('q'):
            break

    #Release the video capture object and close any OpenCV windows
    cap.release()
    cv2.destroyAllWindows()


