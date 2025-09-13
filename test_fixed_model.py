#!/usr/bin/env python3
"""
Test the fixed gesture recognition model
"""

import cv2
import numpy as np
import joblib
import json
import os

def test_fixed_model():
    """Test the fixed model that should recognize all gestures"""
    print("TESTING FIXED GESTURE MODEL")
    print("=" * 40)

    # Load fixed model
    try:
        model = joblib.load("model/fixed_model.pkl")
        with open("model/fixed_class_mapping.json", "r") as f:
            class_mapping = json.load(f)
        print("✅ Fixed model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading fixed model: {e}")
        print("   Run: python fix_model_bias.py first")
        return

    print(f"📊 Model recognizes: {list(class_mapping.values())}")
    print()

    # Test on available data
    test_dirs = ["realistic_augmented", "hand_gesture_dataset/images"]
    total_tests = 0
    total_correct = 0

    print("🧪 Testing on available data...")
    print("-" * 30)

    for test_dir in test_dirs:
        if not os.path.exists(test_dir):
            continue

        print(f"\n📁 Testing {test_dir}:")

        for gesture in os.listdir(test_dir):
            gesture_path = os.path.join(test_dir, gesture)
            if not os.path.isdir(gesture_path):
                continue

            # Test first 2 images per gesture
            image_files = [f for f in os.listdir(gesture_path) if f.endswith('.jpg')][:2]

            if not image_files:
                continue

            gesture_correct = 0
            gesture_total = len(image_files)

            for img_file in image_files:
                img_path = os.path.join(gesture_path, img_file)

                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        continue

                    img_resized = cv2.resize(img, (64, 64))
                    img_flat = img_resized.flatten()

                    prediction = model.predict([img_flat])[0]
                    predicted_gesture = class_mapping.get(str(prediction), "UNKNOWN")

                    is_correct = predicted_gesture == gesture
                    status = "✅" if is_correct else "❌"

                    print(f"  {status} {gesture} → {predicted_gesture}")

                    if is_correct:
                        gesture_correct += 1
                        total_correct += 1

                    total_tests += 1

                except Exception as e:
                    print(f"  Error testing {img_file}: {e}")

            if gesture_total > 0:
                accuracy = (gesture_correct / gesture_total) * 100
                print(".1f")

    print("\n" + "=" * 40)
    print("📊 FINAL RESULTS")
    print("=" * 40)

    if total_tests > 0:
        overall_accuracy = (total_correct / total_tests) * 100
        print(".1f")
        print(f"Total predictions: {total_tests}")
        print(f"Correct predictions: {total_correct}")

        if overall_accuracy >= 80:
            print("\n🎉 EXCELLENT! Model now recognizes all gestures!")
            print("   The bias has been successfully fixed!")
        elif overall_accuracy >= 60:
            print("\n✅ GOOD! Model is much improved!")
            print("   It should now recognize more gesture types")
        elif overall_accuracy >= 40:
            print("\n⚠️  FAIR! Model is better but still needs work")
            print("   Consider collecting more balanced data")
        else:
            print("\n❌ STILL NEEDS IMPROVEMENT")
            print("   May need more training data or different approach")

    print("\n💡 Test with webcam:")
    print("   python visual_test_fixed.py")

def create_visual_test():
    """Create a visual test script for the fixed model"""
    visual_test_code = '''#!/usr/bin/env python3
"""
Visual test for the fixed gesture model
"""

import cv2
import numpy as np
import joblib
import json
import mediapipe as mp

# Load fixed model
model = joblib.load("model/fixed_model.pkl")
with open("model/fixed_class_mapping.json", "r") as f:
    class_mapping = json.load(f)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

print("🎥 Testing fixed model with webcam...")
print("Press 'q' to quit")
print("Show different gestures to test!")

cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        gesture = "No gesture detected"

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Extract landmarks
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                if len(landmarks) == 63:
                    landmarks_array = np.array(landmarks).reshape(1, -1)
                    prediction = model.predict(landmarks_array)[0]
                    gesture = class_mapping.get(str(prediction), "Unknown")

        cv2.putText(frame, f"Gesture: {gesture}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, "Fixed Model - Press 'q' to quit", (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Fixed Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Test completed!")
'''

    with open("visual_test_fixed.py", "w") as f:
        f.write(visual_test_code)

    print("✅ Created visual test script: visual_test_fixed.py")

if __name__ == "__main__":
    test_fixed_model()
    create_visual_test()