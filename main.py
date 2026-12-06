import cv2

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

    #display the frame
    cv2.imshow("Video frame", frame)

    #wait for 1ms for key press to continue or exit if 'q' is pressed
    if cv2.waitKey(1) &0xFF == ord('q'):
        break

#Release the video capture object and close any OpenCV windows
cap.release()
cv2.destroyAllWindows()