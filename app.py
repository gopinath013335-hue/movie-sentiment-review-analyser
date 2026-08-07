import os
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.datasets import imdb

# Parameters
max_features = 10000
maxlen = 200

app = Flask(__name__)

# Load saved model
if os.path.exists("sentiment_model.h5"):
    print("Loading saved model...")
    model = load_model("sentiment_model.h5")
else:
    raise FileNotFoundError("sentiment_model.h5 not found! Train the model first.")

# Load word index
word_index = imdb.get_word_index()

# Load IMDB test dataset
(_, _), (x_test, y_test) = imdb.load_data(num_words=max_features)

# Pad test sequences
x_test = sequence.pad_sequences(x_test, maxlen=maxlen)

# Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

print("=" * 40)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print(f"Model Loss: {loss:.4f}")
print("=" * 40)

# Rule-based word lists
positive_words = ["love","fantastic","awesome","good","attractive",
                  "thrilling","wonderful","sexy","interesting","unbelievable","trending"]
negative_words = ["hate","boring","shit","awful","asshole","bad",
                  "worst","lame","terrible","stupid","bullshit","waste","wrong"]

def predict_sentiment(review: str) -> str:
    text = review.lower()
    if any(word in text for word in positive_words):
        return "Positive 😊"
    if any(word in text for word in negative_words):
        return "Negative 😞"
    
    # Encode for ML model
    encoded = [word_index.get(w, 2) for w in text.split()]
    encoded = [i if i < max_features else 2 for i in encoded]
    padded = sequence.pad_sequences([encoded], maxlen=maxlen)
    prediction = model.predict(padded, verbose=0)[0][0]
    return "Positive 😊" if prediction > 0.5 else "Negative 😞"

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        review = request.form["review"]
        result = predict_sentiment(review)
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
