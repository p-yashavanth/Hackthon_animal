import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from skimage.feature import hog
from tqdm import tqdm
import joblib

# === Step 1: Set up paths and labels ===
base_dir = os.path.join(os.path.dirname(__file__), "animals")

categories = ["buffalo", "cow"]

X = []
y = []

# === Step 2: Load images and extract HOG features ===
print("🔄 Loading and processing images...")
for label, category in enumerate(categories):
    folder_path = os.path.join(base_dir, category)
    for file in tqdm(os.listdir(folder_path), desc=f"Processing {category}"):
        file_path = os.path.join(folder_path, file)
        img = cv2.imread(file_path)

        if img is None:
            continue

        img = cv2.resize(img, (128, 128))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # HOG feature extraction
        features, _ = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2), block_norm='L2-Hys',
                          visualize=True)
        X.append(features)
        y.append(label)

# === Step 3: Convert to NumPy arrays ===
X = np.array(X)
y = np.array(y)
print("✅ Feature extraction complete.")
print("🔢 Feature shape:", X.shape)

# === Step 4: Train-test split ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# === Step 5: Train SVM model ===
print("🧠 Training SVM model...")
clf = SVC(kernel='linear', probability=True)
clf.fit(X_train, y_train)

# === Step 6: Evaluate ===
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"📊 Accuracy: {accuracy * 100:.2f}%")

# === Step 7: Save the model ===
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
joblib.dump((clf, categories), model_path)
print(f"✅ Model saved at: {model_path}")
