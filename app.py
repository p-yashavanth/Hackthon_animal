from flask import Flask, render_template, request
import joblib
import cv2
import numpy as np
from urllib.request import urlopen
from skimage.feature import hog

# === Initialize Flask app ===
app = Flask(__name__)

# === Load trained model and labels ===
model_path = "model.pkl"
clf, categories = joblib.load(model_path)

def predict_image_url(image_url, threshold=0.6):
    try:
        # Read image from the URL
        resp = urlopen(image_url)
        img_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            return "Invalid Image", 0.0

        # Resize and convert to grayscale
        img = cv2.resize(img, (128, 128))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Extract HOG features
        features, _ = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2), block_norm='L2-Hys',
                          visualize=True)

        # Predict using the model
        probs = clf.predict_proba([features])[0]
        confidence = np.max(probs)
        predicted_index = np.argmax(probs)

        if confidence < threshold:
            return "Unknown (Not cow/buffalo)", confidence
        return categories[predicted_index], confidence

    except Exception as e:
        print("Error:", e)
        return "Error processing image", 0.0

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_url = ""

    if request.method == "POST":
        image_url = request.form.get("image_url", "")
        prediction, confidence = predict_image_url(image_url)

    return render_template("index.html", prediction=prediction, image_url=image_url, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)
