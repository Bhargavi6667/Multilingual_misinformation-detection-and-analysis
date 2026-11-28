
from langdetect import detect, detect_langs, LangDetectException

LANGUAGE_NAMES = {
    "ar": "Arabic",
    "de": "German",
    "es": "Spanish",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ka": "Georgian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "sr": "Serbian",
    "ta": "Tamil",
    "tr": "Turkish"
}

# Languages represented in the current training dataset
MODEL_LANGUAGES = set(LANGUAGE_NAMES.keys())


def detect_language(text):

    text = str(text).strip()

    if len(text) < 10:
        return {
            "language_code": None,
            "language_name": "Unknown",
            "confidence": 0.0,
            "supported_by_model": False
        }

    try:
        detected = detect_langs(text)[0]

        language_code = detected.lang
        confidence = round(detected.prob, 4)

        return {
            "language_code": language_code,
            "language_name": LANGUAGE_NAMES.get(
                language_code, "Other / Unknown"
            ),
            "confidence": confidence,
            "supported_by_model": language_code in MODEL_LANGUAGES
        }

    except LangDetectException:
        return {
            "language_code": None,
            "language_name": "Unknown",
            "confidence": 0.0,
            "supported_by_model": False
        }


if __name__ == "__main__":

    test_texts = [
        "This is a sample English sentence for language detection.",
        "यह एक हिंदी भाषा में लिखा गया वाक्य है।",
        "ఇది తెలుగు భాషలో రాసిన ఒక వాక్యం.",
        "இது தமிழ் மொழியில் எழுதப்பட்ட ஒரு வாக்கியம்.",
        "Esta es una oración escrita en español."
    ]

    for text in test_texts:

        result = detect_language(text)

        print("\nText:", text)
        print("Detected language:", result["language_name"])
        print("Language code:", result["language_code"])
        print("Confidence:", result["confidence"])
        print("Supported by current model:", result["supported_by_model"])
