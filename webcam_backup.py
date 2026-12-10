
import cv2
import numpy as np
import joblib
import time
from collections import deque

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

# Eye detection optimization
frame_count = 0
eyes = []

previous_time = time.time()

print("VISION real-time recognition started!")
print("Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Brightness correction
    gray = cv2.convertScaleAbs(
        gray,
        alpha=1.2,
        beta=25
    )

    # Detect eyes every 3rd frame
    frame_count += 1

    small_gray = cv2.resize(gray, (320, 240))

    detected_eyes = eye_cascade.detectMultiScale(
    small_gray,
    scaleFactor=1.05,
    minNeighbors=6,
    minSize=(8, 8),
    maxSize=(100, 100)
)

    # Convert coordinates to original frame size
    all_eyes = [
        (x * 2, y * 2, w * 2, h * 2)
        for (x, y, w, h) in detected_eyes
    ]

    # Remove unusually large detections
    all_eyes = [
        (x, y, w, h)
        for (x, y, w, h) in all_eyes
        if w < 150 and h < 120
    ]

    # Keep only the two most suitable eye detections
    all_eyes = sorted(
        all_eyes,
        key=lambda box: box[2] * box[3]
    )

    eyes = all_eyes[:2]

    # Sort selected eyes from left to right
    eyes = sorted(eyes, key=lambda box: box[0])
    # Process detected eyes on every frame
    for index, (x, y, w, h) in enumerate(eyes):

        eye_crop = gray[y:y+h, x:x+w]
        eye_crop = cv2.resize(eye_crop, (64, 64))
        eye_crop = clahe.apply(eye_crop)

        eye_input = (
            eye_crop.astype("float32") / 255.0
        ).flatten().reshape(1, -1)

        prediction = int(model.predict(eye_input)[0])

        confidence = np.max(
            model.predict_proba(eye_input)
        ) * 100

        if index == 0:
            history = left_eye_history
        else:
            history = right_eye_history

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

        label_y = max(y - 12, 25)

        cv2.putText(
            frame,
            label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Calculate FPS
    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 0.001)
    previous_time = current_time

    # Display header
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
            "Eyes not detected",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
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
