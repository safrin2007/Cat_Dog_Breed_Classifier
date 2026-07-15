import tensorflow as tf
from PIL import Image
import numpy as np

# Load trained model
model = tf.keras.models.load_model("models/cat_dog_classifier.keras")

# Image path
image_path = input("Enter image path: ")

# Open image
img = Image.open(image_path)
img = img.convert("RGB")
img = img.resize((180, 180))

# Convert to array
img_array = np.array(img)

# Normalize
img_array = img_array / 255.0

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Prediction
prediction = model.predict(img_array)

classes = ["Cat", "Dog"]

predicted_class = classes[np.argmax(prediction)]

confidence = np.max(prediction) * 100

print("\nPrediction :", predicted_class)
print(f"Confidence : {confidence:.2f}%")