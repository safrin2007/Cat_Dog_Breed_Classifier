from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import os
from werkzeug.utils import secure_filename

# =========================
# Flask App Configuration
# =========================
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================
# Load Trained Model
# =========================
model = tf.keras.models.load_model("models/cat_dog_classifier.keras")

# IMPORTANT:
# Keep the same order as print(train_dataset.class_names)
class_names = ["Cat", "Dog"]

IMG_SIZE = (180, 180)

# =========================
# Helper Functions
# =========================
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

def preprocess_image(image_path):
    """
    Preprocess image for better real-world predictions.
    Handles phone orientation, cropping, resizing, and normalization.
    """

    img = Image.open(image_path)

    # Fix phone camera orientation using EXIF data
    img = ImageOps.exif_transpose(img)

    # Convert to RGB
    img = img.convert("RGB")

    # Center-crop and resize with high-quality resampling
    img = ImageOps.fit(img, IMG_SIZE, Image.Resampling.LANCZOS)

    # Convert to numpy and normalize
    img_array = np.asarray(img, dtype=np.float32) / 255.0

    # Add batch dimension: (1, 180, 180, 3)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

# =========================
# Routes
# =========================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    # Check if file exists in request
    if "image" not in request.files:
        return render_template(
            "index.html",
            error="Please select an image file."
        )

    file = request.files["image"]

    # Check if user selected a file
    if file.filename == "":
        return render_template(
            "index.html",
            error="Please select an image file."
        )

    # Validate extension
    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error="Only JPG, JPEG, PNG, and WEBP files are supported."
        )

    try:
        # Save uploaded file safely
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Preprocess image
        img_array = preprocess_image(filepath)

        # Predict
        prediction = model.predict(img_array, verbose=0)

        # Debug output
        print("Raw Prediction:", prediction)

        # Get predicted class
        predicted_index = int(np.argmax(prediction[0]))
        predicted_class = class_names[predicted_index]

        # Confidence score
        confidence = float(prediction[0][predicted_index]) * 100

        return render_template(
            "index.html",
            prediction=predicted_class,
            confidence=f"{confidence:.2f}",
            image=filename
        )

    except UnidentifiedImageError:
        return render_template(
            "index.html",
            error="The uploaded file is not a valid image."
        )

    except Exception as e:
        print("Prediction Error:", e)
        return render_template(
            "index.html",
            error="An unexpected error occurred while processing the image."
        )

# =========================
# Run Application
# =========================
if __name__ == "__main__":
    app.run(debug=True)