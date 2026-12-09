import numpy as np

def get_feature_contributions(model, email):
    # Extract pipeline components
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    classes = list(classifier.classes_)

    if len(classes)!= 2:
        raise ValueError(
            "This explanation funtion supports binary classification only."
        )

    # Get model weights
    if hasattr(classifier, "coef_"):
        weights = np.asarray(classifier.coef_)

        if weights.shape[0] !=1:
            raise ValueError("Unsupported coefficient structure.")

        weights = weights[0]

    elif hasattr(classifier, "feature_log_prob_"):
        weights =(
            classifier.feature_log_prob_[1] - classifier.feature_log_prob[0]
        )

    else:
        raise ValueError(
            "Model does not support feature coefficient explanations."
        )

    # Convert email into TF-IDF features
    vector = vectorizer.transform([email])

    # get vocabulary
    feature_names = vectorizer.get_feature_names_out()

    # Extract active features
    indices = vector.indices
    values = vector.data

    # Calculate contributions towards Class 1
    contributions = values * weights[indices]

    # Determine predicted class
    prediction = model.predict([email])[0]

    # Orient contributions towards prediction class
    if prediction == classes[0]:
        contributions = -contributions

    # Prepare feature contribution list
    results =[]

    for index, contribution in zip(
        indices, contributions
    ):
        results.append({
            "word": feature_names[index],
            "contribution": float(contribution)
        })
    # sort by contribution
    results.sort(
        key = lambda x: x["contribution"],
        reverse=True

    )

    supporting =[
        item for item in results
        if item["contribution"] >0
    ]

    opposing =[
        item for item in results
        if item["contribution"] < 0
    ]

    return{
        "prediction": prediction,
        "supporting": supporting[:5],
        "opposing" : sorted(
            opposing,
            key=lambda x: x["contribution"]
        )[:5]
    }