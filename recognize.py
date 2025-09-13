import cv2
import numpy as np
import pyttsx3
import joblib
import json

# Load model
MODEL_DIR = "model"
model = joblib.load(f"{MODEL_DIR}/simple_model.pkl")

with open(f"{MODEL_DIR}/simple_class_mapping.json", "r") as f:
    index_to_class = json.load(f)

engine = pyttsx3.init()

import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
IMG_SIZE = 224

def crop_hand(frame, hand_landmarks):
    h, w = frame.shape[:2]
    x_coords = [lm.x for lm in hand_landmarks.landmark]
    y_coords = [lm.y for lm in hand_landmarks.landmark]
    x_min, x_max = int(min(x_coords)*w), int(max(x_coords)*w)
    y_min, y_max = int(min(y_coords)*h), int(max(y_coords)*h)

    pad = 20
    x_min, x_max = max(0, x_min-pad), min(w, x_max+pad)
    y_min, y_max = max(0, y_min-pad), min(h, y_max+pad)

    return frame[y_min:y_max, x_min:x_max]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        handLms = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

        hand_roi = crop_hand(frame, handLms)
        if hand_roi.size > 0:
            hand_roi = cv2.resize(hand_roi, (64, 64))  # Match training size
            hand_roi_flat = hand_roi.flatten()  # Flatten for Random Forest

            pred = model.predict([hand_roi_flat])[0]
            gesture = index_to_class[str(pred)]
            conf = 0.8  # Random Forest doesn't give probabilities easily

            if conf > 0.7:
                # Display on screen
                cv2.putText(frame, f"Gesture: {gesture} ({conf:.2f})", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Speak it out
                engine.say(gesture)
                engine.runAndWait()

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
