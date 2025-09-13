import cv2
import numpy as np
import joblib
import json
import os
from collections import defaultdict

print("Testing Realistic Gesture Model")
print("=" * 40)

# Load the realistic model
MODEL_DIR = "model"
model = joblib.load(f"{MODEL_DIR}/realistic_model.pkl")

with open(f"{MODEL_DIR}/realistic_class_mapping.json", "r") as f:
    index_to_class = json.load(f)

print(f"Model loaded successfully!")
print(f"Supported gestures: {list(index_to_class.values())}")
print()

# Test on realistic data
test_results = defaultdict(lambda: {'correct': 0, 'total': 0})
total_correct = 0
total_tests = 0

gesture_dirs = ['bad', 'good', 'hello', 'hope', 'peace', 'wait']

print("Testing on realistic data...")
print("-" * 30)

for gesture in gesture_dirs:
    gesture_dir = f"realistic_augmented/{gesture}"

    if not os.path.exists(gesture_dir):
        print(f"Directory not found: {gesture_dir}")
        continue

    # Get first 10 images for testing
    image_files = [f for f in os.listdir(gesture_dir) if f.endswith('.jpg')][:10]

    if not image_files:
        print(f"No images found in {gesture_dir}")
        continue

    print(f"Testing {gesture.upper()}: {len(image_files)} images")

    for img_file in image_files:
        img_path = os.path.join(gesture_dir, img_file)

        # Load and preprocess image
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Resize to match training size
        img_resized = cv2.resize(img, (64, 64))
        img_flat = img_resized.flatten()

        # Make prediction
        prediction = model.predict([img_flat])[0]
        predicted_gesture = index_to_class[str(prediction)]

        # Check if correct
        is_correct = predicted_gesture == gesture
        status = "CORRECT" if is_correct else "WRONG"

        print(f"  {status} {img_file} -> Predicted: {predicted_gesture}")

        if is_correct:
            test_results[gesture]['correct'] += 1
            total_correct += 1

        test_results[gesture]['total'] += 1
        total_tests += 1

print("\n" + "=" * 40)
print("TEST RESULTS")
print("=" * 40)

# Overall accuracy
overall_accuracy = (total_correct / total_tests * 100) if total_tests > 0 else 0
print(".1f")
print(f"Total predictions: {total_tests}")
print(f"Correct predictions: {total_correct}")
print()

# Per-gesture results
print("Per-Gesture Performance:")
for gesture, results in test_results.items():
    accuracy = (results['correct'] / results['total'] * 100) if results['total'] > 0 else 0
    print(".1f")

print("\nTest completed!")

if overall_accuracy >= 90:
    print("EXCELLENT: Realistic model performing perfectly!")
elif overall_accuracy >= 80:
    print("GOOD: Realistic model working well")
else:
    print("FAIR: Consider collecting more realistic data")