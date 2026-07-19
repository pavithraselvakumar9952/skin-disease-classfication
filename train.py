import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split
# Dataset paths
IMAGE_DIR_1 = "./archive (1)/HAM10000_images_part_1"
IMAGE_DIR_2 = "./archive (1)/HAM10000_images_part_2"
CSV_FILE = "./archive (1)/HAM10000_metadata.csv"

# Load metadata
df = pd.read_csv(CSV_FILE)

# Create image path
def get_image_path(image_id):
    path1 = os.path.join(IMAGE_DIR_1, image_id + ".jpg")
    path2 = os.path.join(IMAGE_DIR_2, image_id + ".jpg")
    if os.path.exists(path1):
        return path1
    return path2

df["path"] = df["image_id"].apply(get_image_path)

# Encode labels
df["label"] = df["dx"].astype("category").cat.codes
# Split dataset
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# Image generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col="path",
    y_col="dx",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical"
)

test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col="path",
    y_col="dx",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

# MobileNetV2 Model
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
outputs = Dense(len(train_generator.class_indices), activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
history = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=5
)

# Save model
model.save("skin_disease_model.h5")

print("Training completed successfully!")