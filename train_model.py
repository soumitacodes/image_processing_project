import cv2
import numpy as np
import os
import joblib

from image_processing import extract_features

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

DATASET_PATH = "dataset"
MODEL_PATH = "model/disease_model.pkl"


# Load dataset
X = []
y = []

for class_name in os.listdir(DATASET_PATH):

    class_path = os.path.join(
        DATASET_PATH, class_name
    )

    if not os.path.isdir(class_path):
        continue

    for filename in os.listdir(class_path):

        image_path = os.path.join(
            class_path, filename
        )

        features = extract_features(image_path)

        if features is not None:
            X.append(features)
            y.append(class_name)


X = np.array(X)
y = np.array(y)

if len(X) == 0:
    raise ValueError("No valid images found in dataset.")

if len(np.unique(y)) < 2:
    raise ValueError("At least two disease classes are required.")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

print(
    classification_report(
        y_test, predictions,
        zero_division=0
    )
)

# Save model
os.makedirs("model", exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("Model saved successfully!")
