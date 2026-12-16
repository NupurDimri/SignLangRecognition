
import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("Camera opened:", cap.isOpened())

if not cap.isOpened():
    print("Camera could not be accessed!")
    exit()

while True:
    success, frame = cap.read()

    if not success:
        print("Cannot read camera frame")
        break

    frame = cv2.flip(frame, 1)
    cv2.imshow("Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
