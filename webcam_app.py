
import cv2
import numpy as np
import joblib
import time
from collections import deque


# Create CSRT tracker
def create_tracker():
    return cv2.TrackerCSRT_create()


# Load trained model
model = joblib.load("models/vision_model.pkl")


# Load eye detector
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

if eye_cascade.empty():
    raise RuntimeError("Could not load eye detector.")


# Start webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam.")


# CLAHE preprocessing
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)


# Prediction history
left_eye_history = deque(maxlen=5)
right_eye_history = deque(maxlen=5)


# Tracker variables
trackers = []
tracking_active = False
eyes = []

previous_time = time.time()

print("VISION real-time recognition started!")
print("Press Q to exit.")


while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    gray = cv2.convertScaleAbs(
        gray,
        alpha=1.2,
        beta=25
    )

    # INITIAL EYE DETECTION
    if not tracking_active:

        small_gray = cv2.resize(gray, (320, 240))

        detected_eyes = eye_cascade.detectMultiScale(
            small_gray,
            scaleFactor=1.05,
            minNeighbors=6,
            minSize=(8, 8),
            maxSize=(100, 100)
        )

        all_eyes = [
            (x * 2, y * 2, w * 2, h * 2)
            for (x, y, w, h) in detected_eyes
        ]

        all_eyes = [
            box for box in all_eyes
            if 15 <= box[2] <= 120
            and 15 <= box[3] <= 100
        ]

        # Find a plausible pair
        best_pair = None
        best_score = float("inf")

        for i in range(len(all_eyes)):
            for j in range(i + 1, len(all_eyes)):

                eye1 = all_eyes[i]
                eye2 = all_eyes[j]

                x1, y1, w1, h1 = eye1
                x2, y2, w2, h2 = eye2

                size_difference = abs(w1 - w2) + abs(h1 - h2)

                vertical_difference = abs(
                    (y1 + h1 / 2) - (y2 + h2 / 2)
                )

                horizontal_distance = abs(
                    (x1 + w1 / 2) - (x2 + w2 / 2)
                )

                if (
                    vertical_difference < max(h1, h2) * 0.6
                    and horizontal_distance > min(w1, w2)
                    and size_difference < max(w1, w2)
                ):

                    score = size_difference + vertical_difference

                    if score < best_score:
                        best_score = score
                        best_pair = [eye1, eye2]

        if best_pair is not None:

            eyes = sorted(best_pair, key=lambda box: box[0])

            trackers = []

            for (x, y, w, h) in eyes:

                tracker = create_tracker()

                tracker.init(frame, (x, y, w, h))

                trackers.append(tracker)

            tracking_active = len(trackers) == 2

        else:
            eyes = []

    # TRACK EXISTING EYES
    else:

        tracked_eyes = []
        updated_trackers = []

        for tracker in trackers:

            success, box = tracker.update(frame)

            if success:

                x, y, w, h = map(int, box)

                tracked_eyes.append((x, y, w, h))
                updated_trackers.append(tracker)

        eyes = tracked_eyes
        trackers = updated_trackers

        if len(trackers) != 2:

            tracking_active = False
            trackers = []
            eyes = []

    # PREDICT EYE STATE
    for index, (x, y, w, h) in enumerate(eyes):

        if (
            x < 0 or y < 0
            or x + w > gray.shape[1]
            or y + h > gray.shape[0]
            or w < 10 or h < 10
        ):
            continue

        eye_crop = gray[y:y+h, x:x+w]
        cv2.imshow("VISION - Eye Crop", eye_crop)

        eye_crop = cv2.resize(eye_crop, (64, 64))
        eye_crop = clahe.apply(eye_crop)

        eye_input = (
            eye_crop.astype("float32") / 255.0
        ).flatten().reshape(1, -1)

        prediction = int(model.predict(eye_input)[0])

        confidence = np.max(
            model.predict_proba(eye_input)
        ) * 100

        history = (
            left_eye_history if index == 0
            else right_eye_history
        )

        history.append(prediction)

        smoothed_prediction = (
            1 if sum(history) > len(history) / 2 else 0
        )

        if smoothed_prediction == 1:
            label = f"OPEN {confidence:.1f}%"
            color = (0, 255, 0)
        else:
            label = f"CLOSED {confidence:.1f}%"
            color = (0, 0, 255)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        cv2.putText(
            frame,
            label,
            (x, max(y - 12, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # FPS
    current_time = time.time()

    fps = 1 / max(
        current_time - previous_time,
        0.001
    )

    previous_time = current_time

    cv2.putText(
        frame,
        "VISION - Real-Time Eye Recognition",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    if len(eyes) == 0:

        cv2.putText(
            frame,
            "Searching for eyes...",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    cv2.imshow(
        "VISION - Real-Time Eye Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
