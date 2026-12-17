import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import(
    accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
)

Root=Path(__file__).resolve().parents[1]

df = pd.read_csv(
    Root/"data"/"extrenal"/"phishing_validation_emails_v3.csv"
)

X_external = df["Email Text"].fillna("")

y_external= df["Email Type"].map({
    "Safe Email":0,
    "Phishing Email":1
})

if y_external.isna().any():
    raise ValueError("Unknown labels found in external dataset.")

model=joblib.load(
    Root/"models"/"phishing_pipeline_tuned.joblib"
)

print("Tuned model loaded successfully.")

predictions=model.predict(X_external)

accuracy=accuracy_score(y_external,predictions)
precision=precision_score(y_external,predictions)
recall=recall_score(y_external,predictions)
f1=f1_score(y_external,predictions)

tn,fp,fn,tp=confusion_matrix(
    y_external,predictions,labels=[0,1]
).ravel()

print("\nTUNED MODEL - EXTERNAL VALIDATION")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_external, predictions))

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nClassification Report:")
print(classification_report(
    y_external,
    predictions,
    target_names=["Safe Email", "Phishing Email"]
))

results=pd.DataFrame({
    "Email":X_external,
    "Actual":y_external,
    "Predicted":predictions
})

results.to_csv(
    Root/"models"/"tuned_external_predictions.csv",
    index=False
)
print("\nPrediction saved successfully.")