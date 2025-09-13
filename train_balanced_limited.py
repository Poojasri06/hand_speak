#!/usr/bin/env python3
"""
Train model with limited data using class balancing techniques
"""

import cv2
import numpy as np
import os
import json
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import class_weight
from imblearn.over_sampling import RandomOverSampler
import joblib

print("BALANCED TRAINING WITH LIMITED DATA")
print("=" * 50)

# Configuration
DATA_DIRS = ["realistic_augmented", "hand_gesture_dataset/images", "raw_images"]
MODEL_DIR = "model"
IMG_SIZE = (64, 64)

def load_existing_data():
    """Load all available gesture data"""
    print("Loading existing gesture data...")

    images = []
    labels = []
    gesture_names = set()

    for data_dir in DATA_DIRS:
        if not os.path.exists(data_dir):
            continue

        print(f"Loading from {data_dir}...")

        for gesture in os.listdir(data_dir):
            gesture_path = os.path.join(data_dir, gesture)
            if not os.path.isdir(gesture_path):
                continue

            gesture_names.add(gesture)

            # Load all images for this gesture
            for filename in os.listdir(gesture_path):
                if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue

                img_path = os.path.join(gesture_path, filename)
                img = cv2.imread(img_path)

                if img is not None:
                    img_resized = cv2.resize(img, IMG_SIZE)
                    img_flat = img_resized.flatten()
                    images.append(img_flat)
                    labels.append(gesture)

    if not images:
        print("No data found! Run data collection first.")
        return None, None, None

    X = np.array(images)
    y = np.array(labels)

    print(f"Loaded {len(X)} total samples")
    print(f"Found gestures: {sorted(gesture_names)}")

    return X, y, sorted(gesture_names)

def apply_class_weighting(X, y):
    """Apply class weighting to handle imbalance"""
    print("\nApplying class weighting...")

    # Calculate class weights
    class_weights = class_weight.compute_class_weight(
        'balanced',
        classes=np.unique(y),
        y=y
    )

    # Create weight dictionary
    weight_dict = dict(zip(np.unique(y), class_weights))

    print("Class weights:")
    for gesture, weight in weight_dict.items():
        count = np.sum(y == gesture)
        print(".3f")

    return weight_dict

def apply_oversampling(X, y):
    """Apply oversampling to balance classes"""
    print("\nApplying oversampling...")

    # Count samples per class
    class_counts = Counter(y)
    max_samples = max(class_counts.values())

    print("Before oversampling:")
    for gesture, count in sorted(class_counts.items()):
        print(f"  {gesture}: {count} samples")

    # Apply oversampling
    ros = RandomOverSampler(random_state=42)
    X_resampled, y_resampled = ros.fit_resample(X, y)

    print("
After oversampling:"    new_counts = Counter(y_resampled)
    for gesture, count in sorted(new_counts.items()):
        print(f"  {gesture}: {count} samples")

    return X_resampled, y_resampled

def create_augmented_samples(X, y, target_samples=100):
    """Create additional augmented samples for minority classes"""
    print(f"\nCreating augmented samples (target: {target_samples} per class)...")

    augmented_X = []
    augmented_y = []

    class_counts = Counter(y)

    for gesture in np.unique(y):
        current_count = class_counts[gesture]
        samples_needed = max(0, target_samples - current_count)

        if samples_needed > 0:
            print(f"  Augmenting {gesture}: {current_count} → {target_samples} (+{samples_needed})")

            # Get samples for this gesture
            gesture_indices = np.where(y == gesture)[0]
            gesture_samples = X[gesture_indices]

            # Create augmented versions
            for i in range(samples_needed):
                # Random sample
                sample_idx = np.random.choice(len(gesture_samples))
                sample = gesture_samples[sample_idx].copy()

                # Apply random augmentations
                # 1. Add noise
                noise = np.random.normal(0, 5, sample.shape)
                sample = sample + noise

                # 2. Random brightness change
                brightness_factor = np.random.uniform(0.8, 1.2)
                sample = sample * brightness_factor

                # 3. Ensure valid range
                sample = np.clip(sample, 0, 255)

                augmented_X.append(sample)
                augmented_y.append(gesture)

    if augmented_X:
        X_aug = np.array(augmented_X)
        y_aug = np.array(augmented_y)

        X_combined = np.vstack([X, X_aug])
        y_combined = np.hstack([y, y_aug])

        print(f"Added {len(augmented_X)} augmented samples")
        return X_combined, y_combined
    else:
        print("No augmentation needed")
        return X, y

def train_balanced_model(X, y, gesture_names):
    """Train model with balancing techniques"""
    print("
Training balanced model..."    print("=" * 30)

    # Create label mapping
    label_mapping = {gesture: idx for idx, gesture in enumerate(gesture_names)}

    # Encode labels
    y_encoded = np.array([label_mapping[label] for label in y])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Calculate class weights for training
    class_weights = class_weight.compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )

    # Create sample weights for each training sample
    sample_weights = np.array([class_weights[class_idx] for class_idx in y_train])

    # Train Random Forest with class weighting
    model = RandomForestClassifier(
        n_estimators=150,  # Fewer trees for limited data
        max_depth=15,      # Prevent overfitting
        min_samples_split=3,
        min_samples_leaf=1,
        class_weight='balanced',  # Additional class weighting
        random_state=42,
        n_jobs=-1
    )

    print("Training with class weights...")
    model.fit(X_train, y_train, sample_weight=sample_weights)

    # Evaluate
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)

    print("
Model Performance:"    print(".1f"    print(".1f"
    # Test on a few samples from each class
    print("
Per-class testing:"    for gesture in gesture_names:
        if gesture in label_mapping:
            gesture_idx = label_mapping[gesture]
            gesture_mask = (y_test == gesture_idx)

            if np.sum(gesture_mask) > 0:
                gesture_accuracy = model.score(X_test[gesture_mask], y_test[gesture_mask])
                print(".1f"
    return model, label_mapping, test_accuracy

def save_balanced_model(model, label_mapping):
    """Save the balanced model"""
    print("
Saving balanced model..."    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save model
    model_path = os.path.join(MODEL_DIR, "balanced_model.pkl")
    joblib.dump(model, model_path)

    # Save mapping
    mapping_path = os.path.join(MODEL_DIR, "balanced_class_mapping.json")
    with open(mapping_path, "w") as f:
        json.dump(label_mapping, f, indent=4)

    print(f"Model saved: {model_path}")
    print(f"Mapping saved: {mapping_path}")

def main():
    """Main training workflow"""
    print("Starting balanced training with limited data...")
    print("=" * 50)

    # Load existing data
    X, y, gesture_names = load_existing_data()
    if X is None:
        return

    # Apply class weighting
    class_weights = apply_class_weighting(X, y)

    # Apply oversampling
    X_balanced, y_balanced = apply_oversampling(X, y)

    # Create additional augmented samples
    X_final, y_final = create_augmented_samples(X_balanced, y_balanced, target_samples=50)

    print("
Final dataset:"    print(f"  Total samples: {len(X_final)}")
    print(f"  Features per sample: {X_final.shape[1]}")
    print(f"  Classes: {len(gesture_names)}")

    final_counts = Counter(y_final)
    for gesture, count in sorted(final_counts.items()):
        print(f"  {gesture}: {count} samples")

    # Train model
    model, label_mapping, accuracy = train_balanced_model(X_final, y_final, gesture_names)

    # Save model
    save_balanced_model(model, label_mapping)

    print("
" + "=" * 50)
    print("BALANCED TRAINING COMPLETE!")
    print("=" * 50)

    print(".1f"    print(f"Model saved as: model/balanced_model.pkl")
    print(f"Mapping saved as: model/balanced_class_mapping.json")

    if accuracy >= 0.70:
        print("SUCCESS: Model should now recognize all gestures!")
    elif accuracy >= 0.50:
        print("FAIR: Model improved but may need more data")
    else:
        print("NEEDS IMPROVEMENT: Consider collecting more data")

    print("
Test the model:"    print("python test_balanced_model.py")

if __name__ == "__main__":
    main()