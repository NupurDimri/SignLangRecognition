
import cv2
import mediapipe as mp
import joblib
import pandas as pd
import pyttsx3

# Load trained model
model = joblib.load("models/sign_language_model.pkl")

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera could not be opened!")
    exit()

current_letter = ""
word = ""

while True:
    success, frame = cap.read()

    if not success:
        print("Unable to read camera frame")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    current_letter = ""

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        row = []

        for landmark in hand_landmarks.landmark:
            row.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        features = pd.DataFrame(
            [row],
            columns=model.feature_names_in_
        )

        prediction = model.predict(features)[0]
        current_letter = str(prediction)

        cv2.putText(
            frame,
            "Prediction: " + current_letter,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:
        cv2.putText(
            frame,
            "No hand detected",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # Display formed word
    cv2.putText(
        frame,
        "Text: " + word,
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    # Display instructions
    cv2.putText(
        frame,
        "SPACE: Add Letter | BACKSPACE: Delete",
        (20, 430),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "ENTER: Speak | C: Clear | Q: Quit",
        (20, 465),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("Sign Language Recognition", frame)

    key = cv2.waitKey(1) & 0xFF

    # Add predicted letter
    if key == ord(' '):
        if current_letter:
            word += current_letter
            print("Current text:", word)

    # Delete last letter
    elif key == 8:
        word = word[:-1]

    # Speak completed text
    elif key == 13:
        if word.strip():
            print("Speaking:", word)

            try:
                engine = pyttsx3.init("sapi5")
                engine.setProperty("rate", 150)
                engine.say(word)
                engine.runAndWait()
                engine.stop()
                del engine

            except Exception as e:
                print("Speech error:", e)

    # Clear text
    elif key == ord('c'):
        word = ""
        print("Text cleared!")

    # Exit
    elif key == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
