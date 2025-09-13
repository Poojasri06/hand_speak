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
print(f"Model input shape: {model.input_shape}")
print(f"Model output shape: {model.output_shape}")
print(f"Available classes: {list(index_to_class.values())}")

# Test with a simple prediction
# Create a dummy image
dummy_image = np.random.rand(224, 224, 3).astype(np.float32)
dummy_image = np.expand_dims(dummy_image, axis=0)

print("\nTesting with dummy image...")
pred = model.predict(dummy_image, verbose=0)
print(f"Raw predictions: {pred}")
print(f"Predicted class index: {np.argmax(pred[0])}")
print(f"Predicted class: {index_to_class[str(np.argmax(pred[0]))]}")
print(f"Confidence: {float(pred[0][np.argmax(pred[0])])}")

# Test with all classes
print("\nPrediction probabilities for all classes:")
for i, prob in enumerate(pred[0]):
    class_name = index_to_class.get(str(i), f"class_{i}")
    print(".3f")

print("\nDebug complete!")