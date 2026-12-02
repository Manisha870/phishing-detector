import streamlit as st
import joblib
import re
import numpy as np

from pathlib import Path

st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR/ "models" / "phishing_pipeline.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Train and save your model first.")
    st.stop()

samples = {
    "Select a sample": "",
    "Suspicious sample": """
    Urgent! Your account has been suspended.
    Verify your password immediately by clicking
    the link below to restore access.
    """,
    "Normal sample":"""
    Hello team,
    Our project meeting is scheduled for tomorrow
    at 10 AM. Please review the attached report.
    Regards,
    Manager
    """
}

def security_singals(email):
    urls = re.findall(
        r'https?://\S+|www\.\S+',
        email,
        flags= re.IGNORECASE
    )
    urgency_words =[
        "urgent","immediately","verify",
        "suspended","blocked","password",
        "account","click","limited time"
    ]
    text = email.lower()

    urgency_count = sum(
        text.count(word) for word in urgency_words
    )

    letters = [c for c in email if c.isalpha()]

    uppercase_ratio =(
        sum(c.isupper() for c in letters)/ len(letters)*100
        if letters else 0
    )

    return len(urls), urgency_count, uppercase_ratio

def get_trigger_phrases(email):

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "coef_"):
        weights = classifier.coef_[0]
    elif hasattr(classifier, "feature_log_prob_"):
        weights=(
            classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]

        )
    else:
        return[]

    vector = vectorizer.transform([email])
    feature_names = vectorizer.get_feature_names_out()

    active_indices = vector.indices
    contributions = vector.data * weights[active_indices]

    ranked= sorted(
        zip(
            feature_names[active_indices],contributions
        ),
        key=lambda x: abs(x[1]),
        reverse=True
    )

    return ranked[:5]

st.title("🛡️ Phishing Email Detector")

st.write(
    "Analyze suspicious emails using Machine Learning."
)

st.divider()
st.subheader("Email Analyzer")

sample_choice= st.selectbox(
    "Try a sample email",
    list(samples.keys())
)

email = st.text_area(
    "Paste email content here",
    value= samples[sample_choice],
    height=220,
    placeholder="Entre email sunject and body..."
)

if st.button("Analyze Email", type="primary"):
    if not email.strip():
        st.warning("Please enter an email.")
    else:
        prediction = model.predict([email])[0]
        classes= model.classes_
        class_index= list(classes).index(prediction)

        st.divider()
        st.subheader("Analysis Result")

        if hasattr(model, "predict_proba"):
            probabilities= model.predict_probe([email])[0]

            score= probabilities[class_index]*100

            st.metric(
                "Predicted Class Score",
                f"{score:.2f}"
            )

            st.caption(
                "Model probability for the predicted class. "
                "It is not necessarily a calibrated real-world risk. "
            )
        elif hasattr(model, "decision_function"):
            decision= np.asarray(
                model.decision_function([email])
            ).ravel()[0]

            st.metric(
                "Decision Margin",
                f"{decision:.3f}"
            )

            st.caption(
                "This is an SVM decision score, not a probability."
            )

        else:
            st.info("This model does not provide a confidence score. ")

        st.write(f"**Predicted label: {prediction}**")

        st.info(
            "Label 0/1 meanings must be verified against "
            "the original dataset documentation."
        )

        st.subheader("Security Signals")

        url_count, urgency_count, uppercase_ratio = (
            security_singals(email)
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("URLs detected", url_count)
        col2.metric("Urgency keywords", urgency_count)
        col3.metric("Uppercase ratio", f"{uppercase_ratio:.1f}%")

        st.subheader("Important Email Phrases")

        phrases= get_trigger_phrases(email)

        if phrases:
            for phrase, contribution in phrases:

                direction =(
                    "Supports Class 1"
                    if contribution > 0
                    else "Supports Class 0"
                )

                st.write(
                    f"- **{phrases}** -{direction}"
                )

        else:
            st.write("Trigger phrase explanation unavailable.")

st.divider()

st.caption(
    "AI-Based Phishing Email Detection | Machine Learning Project"
)
                