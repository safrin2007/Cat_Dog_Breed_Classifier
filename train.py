import tensorflow as tf
import os
import pathlib
from PIL import Image
from tensorflow.keras.layers import Rescaling

# ---------------------------------------
# Dataset Path
# ---------------------------------------
dataset_path = pathlib.Path("dataset/PetImages")

print("Dataset Path :", dataset_path)
print("Dataset Exists :", dataset_path.exists())

# ---------------------------------------
# Remove Corrupt Images
# ---------------------------------------
print("\nChecking for corrupt images...\n")

deleted = 0

for image_path in dataset_path.glob("*/*.jpg"):
    try:
        img = Image.open(image_path)
        img = img.convert("RGB")
        img.resize((180, 180))
    except Exception:
        print("Deleting :", image_path)
        os.remove(image_path)
        deleted += 1

print("\nTotal Corrupt Images Deleted :", deleted)

# ---------------------------------------
# Cat & Dog Folders
# ---------------------------------------
cat_path = dataset_path / "Cat"
dog_path = dataset_path / "Dog"

print("Cat Exists :", cat_path.exists())
print("Dog Exists :", dog_path.exists())

# ---------------------------------------
# Count Images
# ---------------------------------------
cat_images = list(cat_path.glob("*.jpg"))
dog_images = list(dog_path.glob("*.jpg"))

print("Total Cat Images :", len(cat_images))
print("Total Dog Images :", len(dog_images))

print("First Cat Image :", cat_images[0])
print("First Dog Image :", dog_images[0])

# ---------------------------------------
# Training Dataset
# ---------------------------------------
train_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(180, 180),
    batch_size=32,
    shuffle=True
)
print(train_dataset.class_names)

# ---------------------------------------
# Validation Dataset
# ---------------------------------------
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(180, 180),
    batch_size=32,
    shuffle=True
)

# ---------------------------------------
# Normalize Images
# ---------------------------------------
normalization_layer = Rescaling(1.0 / 255)

train_dataset = train_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

validation_dataset = validation_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

print(train_dataset)
print(validation_dataset)

# ---------------------------------------
# Check One Batch
# ---------------------------------------
for images, labels in train_dataset.take(1):
    print("Image Batch Shape :", images.shape)
    print("Label Batch Shape :", labels.shape)

# ---------------------------------------
# CNN Model
# ---------------------------------------
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(180, 180, 3)),

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        2,
        activation="softmax"
    )
])

# ---------------------------------------
# Compile Model
# ---------------------------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------------------------------------
# Model Summary
# ---------------------------------------
model.summary()

# ---------------------------------------
# Train Model
# ---------------------------------------
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

# ---------------------------------------
# Save Model
# ---------------------------------------
os.makedirs("models", exist_ok=True)

model.save("models/cat_dog_classifier.keras")

print("\n=====================================")
print("Model Saved Successfully!")
print("Location : models/cat_dog_classifier.keras")
print("=====================================")