import cv2
import numpy as np
import tensorflow as tf
import json
import os

# Load model and mapping
MODEL_DIR = "model"
model = tf.keras.models.load_model(f"{MODEL_DIR}/gesture_model.h5")

with open(f"{MODEL_DIR}/class_mapping.json", "r") as f:
    index_to_class = json.load(f)

print("Model loaded successfully!")
print(f"Available classes: {list(index_to_class.values())}")

# Test with actual images from the dataset
test_images = []
test_labels = []

# Get a few images from different classes
test_dirs = ["bad", "good", "hello", "hope", "peace"]
for gesture in test_dirs:
    gesture_dir = f"hand_gesture_dataset/images/{gesture}"
    if os.path.exists(gesture_dir):
        files = os.listdir(gesture_dir)[:3]  # Take first 3 images
        for file in files:
            img_path = os.path.join(gesture_dir, file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (224, 224))
                img = img / 255.0
                test_images.append(img)
                test_labels.append(gesture)

print(f"\nTesting with {len(test_images)} real images...")

correct_predictions = 0
for i, (img, true_label) in enumerate(zip(test_images, test_labels)):
    img_batch = np.expand_dims(img, axis=0)
    pred = model.predict(img_batch, verbose=0)[0]
    predicted_idx = np.argmax(pred)
    predicted_label = index_to_class[str(predicted_idx)]
    confidence = float(pred[predicted_idx])

    is_correct = predicted_label == true_label
    if is_correct:
        correct_predictions += 1

    print(".3f")

print(f"\nAccuracy on test images: {correct_predictions}/{len(test_images)} = {correct_predictions/len(test_images)*100:.1f}%")

# Show prediction distribution
print("\nPrediction distribution across all test images:")
predictions = []
for img in test_images:
    img_batch = np.expand_dims(img, axis=0)
    pred = model.predict(img_batch, verbose=0)[0]
    predictions.append(np.argmax(pred))

unique, counts = np.unique(predictions, return_counts=True)
for pred_idx, count in zip(unique, counts):
    pred_label = index_to_class[str(pred_idx)]
    print(f"{pred_label}: {count} times")

print("\nTest complete!")