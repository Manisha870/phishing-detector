
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load original cleaned dataset
df = pd.read_csv(r"C:\code\My learning\phishing-detector/data/cleaned_phishing_emails.csv")

X = df["cleaned_text"].fillna("")
y = df["label"]

# Recreate the original internal split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load existing baseline model
baseline = joblib.load(r"C:\code\My learning\phishing-detector/models/phishing_pipeline.joblib")

# Create improved word + character TF-IDF model
features = FeatureUnion([
    (
        "word_tfidf",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=15000,
            sublinear_tf=True
        )
    ),
    (
        "char_tfidf",
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=15000,
            sublinear_tf=True
        )
    )
])

candidate = Pipeline([
    ("features", features),
    ("classifier", LinearSVC(C=1.0))
])

# Train candidate only on original training data
print("Training improved model...")
candidate.fit(X_train, y_train)

# Evaluate both models on the same internal test split
models = {
    "Baseline": baseline,
    "Word + Character TF-IDF": candidate
}

results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n", "=" * 50)
    print("MODEL:", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")
    print("Confusion Matrix:")
    print(cm)
    print("False Positives:", fp)
    print("False Negatives:", fn)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "False_Positives": fp,
        "False_Negatives": fn
    })

# Save comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    r"C:\code\My learning\phishing-detector/models/feature_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Save candidate separately
joblib.dump(
    candidate,
    r"C:\code\My learning\phishing-detector/models/phishing_pipeline_word_char.joblib"
)

print("\nCandidate model saved successfully.")
