import streamlit as st
import joblib
import re
import numpy as np

from pathlib import Path

from src.features import analyze_email_security

from src.explainability import get_feature_contributions

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="wide"
)

# LOAD MODEL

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

LABEL_NAMES ={
    0: "Class 0",
    1: "Class 1"
}

# SAMPLE EMAILS

samples = {
        "Suspicious Email": {
        "subject": "Urgent: Account Suspended",
        "body": """
        Dear Customer,

        Your account has been temporarily suspended.
        Verify your password immediately to restore access.

        Thank you.
        """
    },

    "Normal Email": {
        "subject": "Project Meeting Tomorrow",
        "body": """
        Hello Team,

        Our project meeting is scheduled for tomorrow
        at 10 AM. Please review the attached report.

        Regards,
        Manager
        """
    }

}

# SECURITY ANALYSIS

def security_analysis(email):
    urls = re.findall(
        r'https?://[^\s<>"\']+|www\.[^\s<>"\']+',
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
        len(re.findall(r'\b' + re.escape(word) + r'\b', text))
        for word in urgency_words
    )

    letters = [c for c in email if c.isalpha()]

    uppercase_ratio =(
        sum(c.isupper() for c in letters)/ len(letters)*100
        if letters else 0
    )

    return len(urls), urgency_count, uppercase_ratio

# EXPLAIN MODEL PREDICTION

def get_trigger_phrases(email, prediction):

    try:
        vectorizer = model.named_steps["tfidf"]
        classifier = model.named_steps["classifier"]

        classes = list(classifier.classes_)

        if hasattr(classifier, "coef_"):
            weights = np.asarray(classifier.coef_)

            if weights.shape[0]!=1:
                return []
            weights = weights[0]
        elif hasattr(classifier, "feature_log_prob_"):
            weights=(
                classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]

            )
        else:
            return[]

        if prediction == classes[0]:
            weights = -weights
        vector = vectorizer.transform([email])

        indices = vector.indices
        values = vector.data

        contributions = values*weights[indices]

        feature_names= vectorizer.get_feature_names_out()

        ranked = sorted(
            zip(
                feature_names[indices],
                contributions
            ),
            key=lambda x: x[1],
            reverse=True
        )

        return[
            (word, score)
            for word, score in ranked[:5]
            if score >0
        ]

    except(KeyError, AttributeError, IndexError, ValueError):
        return[]


# HEADER

st.title("🛡️ Phishing Email Detector")

st.write(
    "AI-powered email classification using Machine Learning."
)

st.caption(
    "Analyze email content and identify patterns associated "
    "with the classes learned by the model."
)

st.divider()

# EMAIL INPUT

st.subheader("📧 Email Analyzer")

sample_choice= st.selectbox(
    "Try a sample email",
    ["Choose a sample"] + list(samples.keys())
)

if st.button("Load Selected Sample"):
    if sample_choice in samples:
        st.session_state["subject"] = samples[sample_choice]["subject"]
        st.session_state["body"]= samples[sample_choice]["body"]

    else:
        st.warning("Please select a sample email. ")
subject = st.text_input(
    "Email Subject",
    key= "subject",
    placeholder="Entre email subject..."
)

body= st.text_area(
    "Email Body",
    key="body",
    height=220,
    placeholder="Paste the complete email content here.."
)

analyze = st.button(
    "Analyze Email",
    type="primary",
    use_container_width=True
)

# PREDICTION

if analyze:
    email=  subject + "\n" + body

    if not email.strip():
        st. warning("Please enter an email to analyze.")
    else:

        prediction = model.predict([email])[0]

        class_name= LABEL_NAMES.get(
            prediction,
            str(prediction)
        )

        st.divider()
        st.subheader("📊 Analysis Result")
        st.write("**Predicted Category:**")

        st.markdown(f"##{class_name}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([email])[0]

            predicted_index= list(model.classes_).index(prediction)
            confidence = probabilities[predicted_index]*100

            st.metric(
                "Predicted Class Confidence",
                f"{confidence:.2f}%"
            )

            st.caption(
                "Model confidence is not necessarily a calibrated "
                "probability of real-world phishing risk."
            )

            st.write("Class scores")

            for label, probability in zip(
                model.classes_,
                probabilities
            ):

                name= LABEL_NAMES.get(label, str(label))

                st.write(
                    f"{name}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))

        elif hasattr(model, "decision_function"):
            margin = np.asarray(
                model.decision_function([email])
            ).ravel()[0]

            st.metric(
                "Decision Margin",
                f"{margin:.3f}"
            )
            st.caption(
                "Decision margin is not a probability."
            )

        # SECURITY SIGNALS

        st.divider()

        st.subheader("Security Signals")

        url_count, urgency_count, uppercase_ratio =(
            security_analysis(email)
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "URLs Detected",
            url_count
        )

        col2.metric(
            "Urgency Keywords",
            urgency_count
        )

        col3.metric(
            "Uppercase Ratio",
            f"{uppercase_ratio:.1f}%"
        )

        # ADVANCE THREAT ANALYSIS

        st.divider()
        st.subheader("Advanced Threat Analysis")
        security_report = analyze_email_security(email)

        col1,col2,col3 = st.columns(3)

        col1.metric(
            "Total URLs",
            security_report["total_urls"]
        )

        col2.metric(
            "Flagged URLs",
            security_report["suspicious_urls"]
        )

        col3.metric(
            "URL Indicators",
            security_report["total_url_flags"]
        )

        # URL DETAILS

        st.markdown("### URL Analysis")

        if security_report["url_result"]:
            for result in security_report["url_result"]:
                with st.expander(result["url"]):
                    if result["flags"]:
                        for flag in result["flags"]:
                            st.warning(flag)

                    else:
                        st.success(
                            "No URL pattern indicators detected."
                        )

        else:
            st.info("No URLs detected in this email.")

        # KEYWORD DETAILS

        st.markdown("### Suspicious Language")

        keyword_results = security_report["keyword_results"]

        if keyword_results:
            for category, words in keyword_results.items():
                st.write(f"**{category}**")

                for word in words:
                    st.write(f"-{word}")
        else:
            st.success(
                "No configured suspicious phrases detected."
            )

        # MODEL EXPLANATION

        # st.divider()
        # st.subheader("Important Trigger Phrases")

        # phrases= get_trigger_phrases(
        #     email,
        #     prediction
        # )

        # if phrases:
        #     for phrase, contribution in phrases:

        #         st.write(
        #             f"• **{phrase}** "
        #             f"(Contribution:{contribution:.4f})"
        #         )
        # else:
        #     st.info(
        #         "Feature explanation are unavailable for this model."
        #     )

        # EXPLAINABLE AI

        st.divider()
        st.subheader("Explainable AI")

        st.write(
            "Understand which email features influenced "
            "the machine learning prediction."
        )
        try:

            explanation = get_feature_contributions(model, email)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Supporting Features")

                if explanation["supporting"]:
                    for item in explanation["supporting"]:
                        st.success(
                            f'{item["word"]}'
                            f'(+{item["contribution"]:.4f})'
                        )
                else:
                    st.info("No supporting features found.")

            with col2:
                st.markdown("### Opposing features")

                if explanation["opposing"]:
                    for item in explanation["opposing"]:
                        st.warning(
                            f'{item["word"]}'
                            f'({item["contribution"]:.4f})'
                        )

                else:
                    st.info("No opposing features found.")

            st.caption(
                "Feature contribution are model-based explanations,"
                "not proof that a particular word indicates phishing."
            )

        except( ValueError, AttributeError, KeyError) as error:

            st.warning(f"Explanation unavailable: {error}")

        # DISCLAIMER

        st.divider()
        st.caption(
            "This application is an experimental ML classifier. "
            "It does not guarantee that an email is safe or malicious."
            "Model prediction should not replace security verification."
        )

# FOOTER

st.divider()
st.caption(
    "AI-Based Phishing Email Detection | Machine Learning Project"
)
