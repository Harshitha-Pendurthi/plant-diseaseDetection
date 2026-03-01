from flask import Flask, render_template, request
import os
from predict import predict_image

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Disease Knowledge Base
disease_info = {
    "Tomato Early blight leaf": {
        "cause": "Fungal infection caused by Alternaria solani.",
        "remedy": [
            "Remove infected leaves immediately.",
            "Apply fungicide (chlorothalonil or mancozeb).",
            "Avoid overhead watering.",
            "Ensure proper air circulation.",
            "Rotate crops regularly."
        ]
    },
    "Tomato leaf late blight": {
        "cause": "Caused by Phytophthora infestans in cool and wet conditions.",
        "remedy": [
            "Remove infected plants immediately.",
            "Apply copper-based fungicide.",
            "Avoid excess moisture.",
            "Improve drainage system.",
            "Use resistant varieties."
        ]
    }
}

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        file = request.files["file"]
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        result = predict_image(filepath)

        # Healthy Case → ONLY show classification
        if result["stage"] == "healthy":
            return render_template(
                "index.html",
                stage="healthy",
                confidence=result["confidence"],
                image=file.filename
            )

        # Diseased Case → Show Treatment
        else:
            disease = result["disease"]
            return render_template(
                "index.html",
                stage="diseased",
                disease=disease,
                confidence=result["confidence"],
                severity=result["severity"],
                cause=disease_info[disease]["cause"],
                remedy=disease_info[disease]["remedy"],
                image=file.filename
            )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)