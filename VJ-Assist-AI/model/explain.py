
from typing import List, Dict


def get_prediction_explanation(
    text: str,
    model,
    vectorizer,
    top_n: int = 5
) -> List[Dict]:

    if not text or not text.strip():
        return []

    # Convert ticket text into TF-IDF features
    features = vectorizer.transform([text.strip()])

    # Get predicted category
    prediction = model.predict(features)[0]

    # Get all words from the vectorizer
    feature_names = vectorizer.get_feature_names_out()

    # Get the predicted class index
    classes = list(model.classes_)
    class_index = classes.index(prediction)

    # Get feature log probabilities
    log_probs = model.feature_log_prob_

    # Find competing classes
    other_indices = [
        i for i in range(len(classes))
        if i != class_index
    ]

    # Extract words present in the ticket
    row = features.tocsr()

    explanations = []

    for index, value in zip(row.indices, row.data):

        # Compare predicted class with other classes
        predicted_score = log_probs[class_index, index]

        if other_indices:
            other_score = max(
                log_probs[i, index]
                for i in other_indices
            )
        else:
            other_score = 0.0

        # Calculate feature contribution
        importance = float(
            value * (predicted_score - other_score)
        )

        explanations.append({
            "token": str(feature_names[index]),
            "importance": round(importance, 6),
            "direction": (
                "supports" if importance >= 0
                else "opposes"
            )
        })

    # Sort important words
    explanations.sort(
        key=lambda item: item["importance"],
        reverse=True
    )

    return explanations[:top_n]
