import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import( accuracy_score,precision_score,recall_score,f1_score,confusion_matrix)

Root= Path(__file__).resolve().parents[1]

df= pd.read_csv(Root/"data"/"cleaned_phishing_emails.csv")

X= df["cleaned_text"].fillna("")
y=df["label"]

X_train,X_test,y_train,y_test= train_test_split(
    X,y,test_size=0.20,random_state=42,stratify=y
)

c_values =[0.1,0.5,1,2,5]
results=[]

for c in c_values:
    print("\nTraining Liner SVM with C=",c)

    model= Pipeline([
        ("tfidf",TfidfVectorizer(
            ngram_range=(1,2),
            max_features=15000,
            sublinear_tf=True
        )),
        ("classifier",LinearSVC(C=c))
    ])

    model.fit(X_train,y_train)

    predictions = model.predict(X_test)

    accuracy= accuracy_score(y_test,predictions)
    precision=precision_score(y_test,predictions)
    recall=recall_score(y_test,predictions)
    f1=f1_score(y_test,predictions)

    tn,fp,fn,tp = confusion_matrix(
        y_test,predictions,labels=[0,1]
    ).ravel()

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1:", round(f1 * 100, 2), "%")
    print("False Positives:", fp)
    print("False Negatives:", fn)

    results.append({
        "C":c,
        "Accuracy":accuracy,
        "Precision":precision,
        "Recall":recall,
        "F1":f1,
        "False_Positives":fp,
        "False_Negatives":fn
    })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        Root/"models"/"svm_tuning_results.csv",
        index=False
    )

    print("\nFinal Comparison")
    print(results_df.to_string(index=False))

    best_index= results_df["F1"].idxmax()
    best_c=results_df.loc[best_index,"C"]
    print("\nBest C value:",best_c)