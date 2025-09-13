import cv2
import numpy as np
import joblib
import json
import os
from collections import defaultdict

print("Hand Speak - Gesture Recognition Test")
print("=" * 50)

# Load the working model
MODEL_DIR = "model"
model = joblib.load(f"{MODEL_DIR}/simple_model.pkl")

with open(f"{MODEL_DIR}/simple_class_mapping.json", "r") as f:
    index_to_class = json.load(f)

print(f"OK Model loaded successfully!")
print(f"Supported gestures: {list(index_to_class.values())}")
print()

# Test gestures with sample images
test_results = defaultdict(list)
total_tests = 0
correct_predictions = 0

gesture_dirs = ['bad', 'good', 'hello', 'hope', 'peace', 'wait']

print("Testing gesture recognition...")
print("-" * 30)

for gesture in gesture_dirs:
    gesture_dir = f"hand_gesture_dataset/images/{gesture}"

    if not os.path.exists(gesture_dir):
        print(f"WARNING Directory not found: {gesture_dir}")
        continue

    # Get first 5 images for testing
    image_files = [f for f in os.listdir(gesture_dir) if f.endswith('.jpg')][:5]

    if not image_files:
        print(f"WARNING No images found in {gesture_dir}")
        continue

    print(f"\nTesting {gesture.upper()} gesture:")

    gesture_correct = 0
    gesture_total = len(image_files)

    for i, img_file in enumerate(image_files):
        img_path = os.path.join(gesture_dir, img_file)

        # Load and preprocess image
        img = cv2.imread(img_path)
        if img is None:
            print(f"  ERROR Could not load: {img_file}")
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
            gesture_correct += 1
            correct_predictions += 1

        total_tests += 1

    # Gesture accuracy
    gesture_accuracy = (gesture_correct / gesture_total * 100) if gesture_total > 0 else 0
    print(f"   {gesture.upper()}: {gesture_correct}/{gesture_total} correct ({gesture_accuracy:.1f}%)")
    test_results[gesture] = {
        'correct': gesture_correct,
        'total': gesture_total,
        'accuracy': gesture_accuracy
    }

print("\n" + "=" * 50)
print("FINAL TEST RESULTS")
print("=" * 50)

# Overall accuracy
overall_accuracy = (correct_predictions / total_tests * 100) if total_tests > 0 else 0
print(".1f")
print(f"Total predictions: {total_tests}")
print(f"Correct predictions: {correct_predictions}")
print()

# Per-gesture results
print("Per-Gesture Performance:")
for gesture, results in test_results.items():
    accuracy = results['accuracy']
    correct = results['correct']
    total = results['total']

    # Status based on accuracy
    if accuracy >= 80:
        status = "EXCELLENT"
    elif accuracy >= 60:
        status = "GOOD"
    else:
        status = "NEEDS IMPROVEMENT"

    print(f"   {gesture.upper()}: {correct}/{total} correct ({accuracy:.1f}%) - {status}")

print()
print("Gesture recognition test completed!")

# Summary
if overall_accuracy >= 70:
    print("SUCCESS: Model performance is GOOD - Ready for use!")
elif overall_accuracy >= 50:
    print("WARNING: Model performance is FAIR - May need improvement")
else:
    print("ERROR: Model performance needs significant improvement")

print("\nTips for better accuracy:")
print("   - Ensure good lighting for hand detection")
print("   - Keep hand clearly visible in frame")
print("   - Use consistent hand orientation")
print("   - Consider adding more training data")