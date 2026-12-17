import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

Root = Path(__file__).resolve().parents[1]

df= pd.read_csv(Root/"data"/"cleaned_phishing_emails.csv")

X= df["cleaned_text"].fillna("")
y= df["label"]

X_train,X_test,y_train,y_test= train_test_split(
    X,y,test_size=0.20,random_state=42,stratify=y
)

tuned_model= Pipeline([
    ("tfidf",TfidfVectorizer(
        ngram_range=(1,2),
        max_features=15000,
        sublinear_tf=True
    )),
    ("classifier",LinearSVC(C=2.0))
])

print("Training tuned Liner SVM...")
tuned_model.fit(X_train,y_train)

joblib.dump(
    tuned_model,
    Root/"models"/"phishing_pipeline_tuned.joblib"
)

print("Tuned model saved successfully.")