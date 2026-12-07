import pandas as pd
import joblib

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Load Dataset
data = pd.read_csv("spam.csv")

# Input and Output
X = data["message"]
y = data["label"]

# Create AI Model
model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

# Train Model
model.fit(X, y)

# Save Model
joblib.dump(model, "spam_model.pkl")

print("Spam Detection Model Trained Successfully!")