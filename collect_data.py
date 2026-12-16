
import cv2
import mediapipe as mp
import csv
import os

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Dataset setup
os.makedirs("dataset", exist_ok=True)

file_path = "dataset/landmarks.csv"

header = ["label"]
for i in range(21):
    header.extend([f"x{i}", f"y{i}", f"z{i}"])

if not os.path.exists(file_path):
    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

# Static ASL letters (J and Z involve movement)
letters = "ABCDEFGHIKLMNOPQRSTUVWXY"

# Start camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened!")
    exit()

current_index = 0
current_label = letters[current_index]
samples = 0
target_samples = 100

print("Starting dataset collection...")
print("Show the selected ASL hand sign.")
print("Press SPACE to save a sample.")
print("Press Q to quit.")

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Unable to read camera frame.")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    hand_landmarks = None

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

    cv2.putText(
        frame,
        f"Letter: {current_label}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Samples: {samples}/{target_samples}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "SPACE: Capture | Q: Quit",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("Sign Language Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 32:

        if hand_landmarks is None:
            print("No hand detected! Try again.")
            continue

        row = [current_label]

        for landmark in hand_landmarks.landmark:
            row.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        with open(file_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)

        samples += 1
        print(f"{current_label}: {samples}/{target_samples}")

        if samples >= target_samples:

            print(f"Completed letter {current_label}!")

            current_index += 1

            if current_index >= len(letters):
                print("All static letters collected!")
                break

            current_label = letters[current_index]
            samples = 0

            print(f"Now show the ASL sign for {current_label}")

    elif key == ord("q"):
        print("Collection stopped by user.")
        break

cap.release()
hands.close()
cv2.destroyAllWindows()

print("Dataset collection finished!")
print("Saved at:", file_path)
