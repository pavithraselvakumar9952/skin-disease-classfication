from flask import Flask, render_template, request
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)
model = load_model("skin_disease_model.h5")

class_names = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    if file:
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        result = model.predict(img_array)

        pred_index = np.argmax(result)
        prediction = class_names[pred_index]
        confidence = round(float(result[0][pred_index]) * 100, 2)

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=confidence
        )

    return render_template(
        "index.html",
        prediction="No image selected"
    )

if __name__ == "__main__":
    app.run(debug=True)