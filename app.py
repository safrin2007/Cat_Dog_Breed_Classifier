from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Create Flask application
app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create the upload folder if it does not exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained deep learning model
model = tf.keras.models.load_model("models/cat_dog_classifier.keras")

# IMPORTANT:
# Ensure the class order matches the output of
# print(train_dataset.class_names) in train.py
class_names = ["Cat", "Dog"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Check whether an image was uploaded
    if "image" not in request.files:
        return "No image uploaded"

    file = request.files["image"]

    # Check if a file was selected
    if file.filename == "":
        return "No file selected"

    # Save the uploaded image
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    # Load and preprocess the image
    img = Image.open(filepath).convert("RGB")
    img = img.resize((180, 180))

    img_array = np.array(img, dtype=np.float32)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Perform prediction using the trained model
    prediction = model.predict(img_array, verbose=0)

    # Print raw prediction values for debugging
    print("Raw Prediction:", prediction)

    # Get the predicted class index
    predicted_index = np.argmax(prediction[0])

    # Retrieve the predicted class name and confidence score
    predicted_class = class_names[predicted_index]
    confidence = float(prediction[0][predicted_index]) * 100

    # Display the prediction result on the webpage
    return render_template(
        "index.html",
        prediction=predicted_class,
        confidence=f"{confidence:.2f}",
        image=file.filename
    )


if __name__ == "__main__":
    app.run(debug=True)