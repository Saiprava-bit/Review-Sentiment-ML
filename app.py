from flask import Flask, render_template, request
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def clean_text(text):
    text = text.lower()
    text = re.sub('<.*?>', '', text)
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = ' '.join(
        word for word in text.split()
        if word not in stopwords.words('english')
    )
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    sentiment = None
    confidence = None

    if request.method == "POST":
        review = request.form["review"]
        cleaned = clean_text(review)
        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]
        prob = model.predict_proba(vector)[0]

        sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"
        confidence = f"{max(prob) * 100:.2f}%"

    return render_template(
        "index.html",
        sentiment=sentiment,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)
