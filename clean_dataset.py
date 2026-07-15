import pathlib
import os
import tensorflow as tf

dataset_path = pathlib.Path("dataset/PetImages")

deleted = 0

print("Checking dataset...\n")

for image_path in dataset_path.glob("*/*.jpg"):

    try:
        image = tf.io.read_file(str(image_path))
        image = tf.image.decode_jpeg(image, channels=3)

    except Exception:

        print("Deleted :", image_path)

        os.remove(image_path)

        deleted += 1

print("\n====================")
print("Deleted Images :", deleted)
print("====================")