from flask import Flask, render_template, request, jsonify
import joblib

from preprocess import clean_text
from responses import RESPONSES

app = Flask(__name__)

# Load ML model
vectorizer = joblib.load("model/vectorizer.pkl")
model = joblib.load("model/classifier.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "")

    cleaned = clean_text(user_message)
    vector = vectorizer.transform([cleaned])
    intent = model.predict(vector)[0]

    response = RESPONSES.get(intent, RESPONSES["GENERAL"])

    return jsonify({"reply": response})

if __name__ == "__main__":
    app.run(debug=True)
