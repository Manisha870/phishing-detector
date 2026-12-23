import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import confusion_matrix

Root = Path(__file__).resolve().parents[1]

data_path = Root/"data"/"extrenal"/"Phishing_validation_emails_v3.csv"
metadata_path = Root/"data"/"extrenal"/"phishing_v3_metadata.csv"

df = pd.read_csv(data_path)
metadata = pd.read_csv(metadata_path)

if len(df) != len(metadata):
    raise ValueError("Email and metadata row cpunts do not match.")

model = joblib.load(
    Root/"models"/"phishing_pipeline.joblib"
)

X= df["Email Text"].fillna("")

y_true = df["Email Type"].map({
    "Safe Email":0,
    "Phishing Email":1
})

if y_true.isna().any():
    raise ValueError("Unknown label found.")

y_pred = model.predict(X)

report = pd.DataFrame({
    "email_text":X,
    "actual":y_true,
    "predicted":y_pred
})

report = pd.concat(
    [report.reset_index(drop=True),metadata.reset_index(drop=True)],
    axis=1
)

report["error_type"]="Correct"

report.loc[
    (report["actual"]==0) & (report["predicted"]==1),
    "error_type"
]= "False Positive"

report.loc[
    (report["actual"]==1) & (report["predicted"]==0),
    "error_type"
] = "False Negative"

errors = report[report["error_type"] != "Correct"].copy()

errors.to_csv(
    Root/"models"/"external_error_analysis.csv",
    index=False
)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_true,y_pred,labels=[0,1]))

print("\nERROR COUNTS")
print(errors["error_type"].value_counts())

print("\nERROR BY SOURSE CATEGORY")
print(
    pd.crosstab(
        errors["source_category"],
        errors["error_type"]
    )
)

print("\nERROR BY TEMPLATE")
template_error =(
    errors.groupby(["template_id","error_type"])
    .size()
    .unstack(fill_value=0)
)

print(template_error.to_string())

template_error.to_csv(
    Root/"models"/"error_summary_by_template.csv"
)

print("\nSAVED..")