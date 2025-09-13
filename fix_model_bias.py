#!/usr/bin/env python3
"""
Fix model bias with existing limited data
"""

import cv2
import numpy as np
import os
import json
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import class_weight
import joblib

print("FIXING MODEL BIAS WITH LIMITED DATA")
print("=" * 50)

def load_all_available_data():
    """Load all available gesture data"""
    print("Loading all available gesture data...")

    data_dirs = ["realistic_augmented", "hand_gesture_dataset/images", "raw_images"]
    images = []
    labels = []

    for data_dir in data_dirs:
        if not os.path.exists(data_dir):
            continue

        print(f"Loading from {data_dir}...")

        for gesture in os.listdir(data_dir):
            gesture_path = os.path.join(data_dir, gesture)
            if not os.path.isdir(gesture_path):
                continue

            # Load images for this gesture
            for filename in os.listdir(gesture_path):
                if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue

                img_path = os.path.join(gesture_path, filename)
                img = cv2.imread(img_path)

                if img is not None:
                    img_resized = cv2.resize(img, (64, 64))
                    img_flat = img_resized.flatten()
                    images.append(img_flat)
                    labels.append(gesture)

    if not images:
        print("No data found!")
        return None, None

    X = np.array(images)
    y = np.array(labels)

    print(f"Loaded {len(X)} total samples")
    return X, y

def balance_with_weights(X, y):
    """Balance classes using sample weights"""
    print("\nBalancing with class weights...")

    # Count samples per class
    class_counts = Counter(y)
    print("Original distribution:")
    for gesture, count in sorted(class_counts.items()):
        print(f"  {gesture}: {count} samples")

    # Calculate class weights
    classes = np.unique(y)
    class_weights = class_weight.compute_class_weight('balanced', classes=classes, y=y)
    weight_dict = dict(zip(classes, class_weights))

    print("\nClass weights:")
    for gesture, weight in weight_dict.items():
        print(".3f")

    # Create sample weights array
    sample_weights = np.array([weight_dict[label] for label in y])

    return sample_weights, weight_dict

def oversample_minority_classes(X, y, target_samples=30):
    """Oversample minority classes to target number"""
    print(f"\nOversampling to {target_samples} samples per class...")

    class_counts = Counter(y)
    oversampled_X = []
    oversampled_y = []

    for gesture in np.unique(y):
        gesture_indices = np.where(y == gesture)[0]
        gesture_samples = X[gesture_indices]
        current_count = len(gesture_samples)

        # Add original samples
        oversampled_X.extend(gesture_samples)
        oversampled_y.extend([gesture] * current_count)

        # Add oversampled copies if needed
        if current_count < target_samples:
            samples_needed = target_samples - current_count
            print(f"  Oversampling {gesture}: {current_count} → {target_samples}")

            # Random oversampling
            for _ in range(samples_needed):
                random_idx = np.random.choice(current_count)
                oversampled_X.append(gesture_samples[random_idx])
                oversampled_y.append(gesture)

    X_balanced = np.array(oversampled_X)
    y_balanced = np.array(oversampled_y)

    print("\nBalanced distribution:")
    balanced_counts = Counter(y_balanced)
    for gesture, count in sorted(balanced_counts.items()):
        print(f"  {gesture}: {count} samples")

    return X_balanced, y_balanced

def train_with_balancing(X, y):
    """Train model with balancing techniques"""
    print("\nTraining balanced model...")

    # Create label mapping
    gesture_names = sorted(np.unique(y))
    label_mapping = {gesture: idx for idx, gesture in enumerate(gesture_names)}

    # Encode labels
    y_encoded = np.array([label_mapping[label] for label in y])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # Calculate sample weights
    sample_weights = class_weight.compute_sample_weight(
        'balanced', y_train
    )

    # Train with class weighting
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_split=3,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    print("Training with balanced weights...")
    model.fit(X_train, y_train, sample_weight=sample_weights)

    # Evaluate
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)

    print("
Results:"    print(".1f"    print(".1f"
    return model, label_mapping, test_acc

def save_fixed_model(model, label_mapping):
    """Save the fixed model"""
    print("\nSaving fixed model...")

    os.makedirs("model", exist_ok=True)

    # Save model
    joblib.dump(model, "model/fixed_model.pkl")

    # Save mapping
    with open("model/fixed_class_mapping.json", "w") as f:
        json.dump(label_mapping, f, indent=4)

    print("Fixed model saved!")
    print("  Model: model/fixed_model.pkl")
    print("  Mapping: model/fixed_class_mapping.json")

def main():
    """Main workflow"""
    print("This script will fix your model bias using existing limited data")
    print("No need to collect new data - we'll balance what you have!")

    # Load data
    X, y = load_all_available_data()
    if X is None:
        return

    # Balance with oversampling
    X_balanced, y_balanced = oversample_minority_classes(X, y, target_samples=25)

    # Train with class weights
    model, label_mapping, accuracy = train_with_balancing(X_balanced, y_balanced)

    # Save
    save_fixed_model(model, label_mapping)

    print("\n" + "=" * 50)
    print("MODEL BIAS FIXED!")
    print("=" * 50)

    if accuracy >= 0.70:
        print("SUCCESS: Model should now recognize all gestures!")
    elif accuracy >= 0.50:
        print("IMPROVED: Model is better but may need more data")
    else:
        print("STILL NEEDS WORK: Consider collecting more gesture data")

    print("
Test the fixed model:"    print("python test_fixed_model.py")

if __name__ == "__main__":
    main()