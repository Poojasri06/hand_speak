import cv2
import mediapipe as mp
import numpy as np
import joblib
import json
import pyttsx3

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Load model
MODEL_DIR = "model"
model = joblib.load(f"{MODEL_DIR}/simple_model.pkl")

with open(f"{MODEL_DIR}/simple_class_mapping.json", "r") as f:
    index_to_class = json.load(f)

# Initialize text-to-speech
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # Adjust speech speed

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

# Start webcam
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        handLms = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

        hand_roi = crop_hand(frame, handLms)
        if hand_roi.size > 0:
            hand_roi = cv2.resize(hand_roi, (64, 64))  # Match training size
            hand_roi_flat = hand_roi.flatten()  # Flatten for Random Forest

            pred = model.predict([hand_roi_flat])[0]
            gesture = index_to_class[str(pred)]
            conf = 0.8  # Random Forest doesn't give probabilities easily

            if conf > 0.7:  # threshold
                # Display prediction on screen
                cv2.putText(frame, f"{gesture} ({conf:.2f})", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)

                # Speak the predicted gesture
                engine.say(gesture)
                engine.runAndWait()

    cv2.imshow("Gesture Translator", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
