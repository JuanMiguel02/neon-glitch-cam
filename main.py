import cv2
import mediapipe as mp
import time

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

    cap = cv2.VideoCapture(0) #default camera

    #check if the video was opened successfully
    if not cap.isOpened():
        print("Error: Camera already used")
    else:
        print("Webcam accessed succesffully")

    #Read and display each frame of the video
    while True: 
        ret, frame = cap.read()

        if not ret: 
            print("End of video or error occurred.")
            break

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
                for point in face: #iterate every point (478) of a face
                    cx = int(point.x * width) #coordenate x
                    cy = int(point.y * heigth) #coordenate y 
                    cv2.circle(frame, (cx, cy), 1, (0, 255, 0), -1)

        #display the frame
        cv2.imshow("Video frame", cv2.flip(frame, 1))

        #wait for 1ms for key press to continue or exit if 'q' is pressed
        if cv2.waitKey(1) &0xFF == ord('q'):
            break

    #Release the video capture object and close any OpenCV windows
    cap.release()
    cv2.destroyAllWindows()