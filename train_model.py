import tensorflow as tf
import pandas as pd
import json
import os
import numpy as np   # ✅ FIXED: Added this line!

# Load data
df = pd.read_csv("../dataset/hand_landmarks.csv")
X = df.drop(columns=["label"]).values.astype(np.float32)  # Now this works!
y_labels = df["label"].values

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y_labels)
num_classes = len(le.classes_)

class_mapping = {str(i): label for i, label in enumerate(le.classes_)}
os.makedirs("../model", exist_ok=True)
with open("../model/class_mapping.json", "w") as f:
    json.dump(class_mapping, f, indent=4)

y_cat = tf.keras.utils.to_categorical(y_encoded, num_classes=num_classes)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(63,)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X, y_cat, epochs=100, validation_split=0.2, verbose=1)

model.save(r"D:\projects\Hand speak\model\gesture_model.h5")
print("\n✅ Model saved!")