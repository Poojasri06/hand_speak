import cv2
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

print("Creating a working gesture recognition model...")

# Load some sample data
images = []
labels = []
class_names = ['bad', 'good', 'hello', 'hope', 'peace', 'wait']
class_to_idx = {name: idx for idx, name in enumerate(class_names)}

# Load a few images from each class
for gesture in class_names:
    gesture_dir = f"hand_gesture_dataset/images/{gesture}"
    if os.path.exists(gesture_dir):
        files = os.listdir(gesture_dir)[:10]  # Take first 10 images
        for file in files:
            img_path = os.path.join(gesture_dir, file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (64, 64))  # Smaller size for faster processing
                img_flat = img.flatten()  # Flatten to 1D array
                images.append(img_flat)
                labels.append(class_to_idx[gesture])

print(f"Loaded {len(images)} images from {len(class_names)} classes")

if len(images) > 0:
    X = np.array(images)
    y = np.array(labels)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train a simple Random Forest model
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Test accuracy
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)

    print(".1f")
    print(".1f")

    # Save the model
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/simple_model.pkl")

    # Save class mapping
    with open("model/simple_class_mapping.json", "w") as f:
        json.dump(class_to_idx, f, indent=4)

    print("Model saved as model/simple_model.pkl")
    print("Class mapping saved as model/simple_class_mapping.json")

    # Test the model
    print("\nTesting the model...")
    test_predictions = model.predict(X_test[:5])
    for i, pred in enumerate(test_predictions):
        true_class = class_names[y_test[i]]
        pred_class = class_names[pred]
        print(f"Sample {i+1}: True={true_class}, Predicted={pred_class}")

else:
    print("No training data found!")

print("Working model creation complete!")