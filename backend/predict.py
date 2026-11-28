
import joblib

from backend.evidence import search_evidence
from backend.language import detect_language


# Load the trained model
MODEL_PATH = "models/misinformation_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_text(text):

    text = str(text).strip()

    # Validate input
    if not text:
        return {
            "success": False,
            "message": "Please enter some text to analyze."
        }

    if len(text) < 10:
        return {
            "success": False,
            "message": "Please enter at least 10 characters."
        }

    # Detect language
    language_result = detect_language(text)

    # Check whether the language is supported
    if not language_result["supported_by_model"]:
        return {
            "success": False,
            "message": (
                "This language is not currently supported "
                "by the misinformation detection model."
            ),
            "language": language_result
        }

    # Predict classification
    prediction = int(model.predict([text])[0])

    # Get prediction probabilities
    probabilities = model.predict_proba([text])[0]

    credible_probability = round(
        float(probabilities[0]) * 100, 2
    )

    misinformation_probability = round(
        float(probabilities[1]) * 100, 2
    )

    # Prepare prediction label
    label = (
        "Misinformation"
        if prediction == 1
        else "Credible"
    )

    # Retrieve related evidence in the detected language
    evidence_results = search_evidence(
        text,
        language_result["language_code"],
        top_k=5
    )

    # Return complete analysis
    return {
        "success": True,
        "prediction": label,
        "prediction_label": prediction,
        "language": language_result,
        "confidence": round(
            float(probabilities[prediction]) * 100, 2
        ),
        "credible_probability": credible_probability,
        "misinformation_probability": misinformation_probability,
        "evidence": evidence_results
    }


if __name__ == "__main__":

    test_texts = [
        "Esta es una oración escrita en español.",
        "यह एक हिंदी भाषा में लिखा गया वाक्य है।",
        "இது தமிழ் மொழியில் எழுதப்பட்ட ஒரு வாக்கியம்.",
        "This is a sample English sentence for language detection."
    ]

    for text in test_texts:

        print("\nInput:", text)

        result = predict_text(text)

        print("Prediction result:", result)

        if result["success"]:
            print("\nRetrieved Evidence:")

            for number, evidence in enumerate(
                result["evidence"], start=1
            ):
                print(f"\nEvidence {number}:")
                print("Text:", evidence["evidence_text"][:200])
                print("Source:", evidence["source"])
                print(
                    "Similarity:",
                    evidence["similarity_score"],
                    "%"
                )
