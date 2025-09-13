import tensorflow as tf
import json
import numpy as np

print("Loading model...")
model = tf.keras.models.load_model("model/gesture_model.h5")
print("Model loaded!")

with open("model/class_mapping.json", "r") as f:
    mapping = json.load(f)
print(f"Class mapping: {mapping}")

# Test with zeros
zeros = np.zeros((1, 224, 224, 3))
pred = model.predict(zeros, verbose=0)
print(f"Prediction on zeros: {pred}")
print(f"Predicted class: {mapping[str(np.argmax(pred))]}")

# Test with ones
ones = np.ones((1, 224, 224, 3))
pred = model.predict(ones, verbose=0)
print(f"Prediction on ones: {pred}")
print(f"Predicted class: {mapping[str(np.argmax(pred))]}")

print("Test complete!")