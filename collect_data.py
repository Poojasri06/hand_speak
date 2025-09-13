import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import os

# Create folders if not exist
if not os.path.exists("dataset"):
    os.makedirs("dataset")
if not os.path.exists("model"):
    os.makedirs("model")

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# 👇 ONLY THESE 4 GESTURES — EXACTLY WHAT YOU WANT TO RECOGNIZE
gestures = ["Hello", "Yes", "No", "Thank You"]
samples_per_gesture = 100  # Increase if needed

all_data = []

# Function to extract landmarks (x,y,z for 21 points → 63 values)
def extract_landmarks(handLms):
    return [coord for lm in handLms.landmark for coord in (lm.x, lm.y, lm.z)]

# Start webcam
cap = cv2.VideoCapture(0)

for gesture in gestures:
    print(f"\n📸 Recording: '{gesture}' — Show the gesture for {samples_per_gesture} frames...")
    print("Press ENTER to start...")
    cv2.waitKey(0)  # Wait for user to press key

    count = 0
    while count < samples_per_gesture:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to read frame. Skipping...")
            continue

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)

        if result.multi_hand_landmarks:
            handLms = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            landmarks = extract_landmarks(handLms)

            # ✅ ONLY append if we have exactly 63 landmark values
            if len(landmarks) == 63:
                landmarks.append(gesture)
                all_data.append(landmarks)
                count += 1
                print(f"✅ Collected {count}/{samples_per_gesture} for '{gesture}'", end='\r')
            else:
                print(f"❌ Invalid landmark length: {len(landmarks)} — skipping frame", end='\r')

        else:
            # No hand detected — don't record anything
            pass

        # Display feedback
        cv2.putText(frame, f"Gesture: {gesture} ({count}/{samples_per_gesture})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press ESC to quit early",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1)
        cv2.imshow("Collecting Gesture Data", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit entire collection
            break

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# Create column names: x1,y1,z1, x2,y2,z2, ..., x21,y21,z21, label
columns = [f"{axis}{i}" for i in range(1, 22) for axis in ("x", "y", "z")]
columns.append("label")

# Save CSV — overwrite existing file!
csv_path = "dataset/hand_landmarks.csv"
df = pd.DataFrame(all_data, columns=columns)
df.to_csv(csv_path, index=False)

print(f"\n✅ Dataset saved at: {csv_path}")
print(f"📊 Total valid samples collected: {len(all_data)}")
print(f"🏷️  Unique gestures: {df['label'].unique().tolist()}")