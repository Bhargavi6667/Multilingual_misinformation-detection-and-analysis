import re
import unicodedata
import pandas as pd


# Labels used by the TruthLens classification model
LABEL_MAP = {
    "misinformation": 1,
    "fake": 1,
    "false": 1,
    "credible": 0,
    "real": 0,
    "true": 0
}


def clean_text(text):
    """
    Basic text cleaning that preserves multilingual characters.
    """

    if pd.isna(text):
        return ""

    text = str(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def prepare_dataset(file_path):
    """
    Load, validate and preprocess the misinformation dataset.
    Expected columns: text, label, language, domain.
    """

    df = pd.read_csv(file_path)

    required_columns = ["text", "label", "language", "domain"]

    # Check required columns
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Remove rows with missing essential information
    df = df.dropna(
        subset=["text", "label", "language"]
    ).copy()

    # Clean text
    df["text"] = df["text"].apply(clean_text)

    # Normalize labels
    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(LABEL_MAP)
    )

    # Remove unsupported labels
    df = df.dropna(subset=["label"]).copy()

    # Remove empty text
    df = df[df["text"] != ""]

    # Normalize language codes
    df["language"] = (
        df["language"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Convert labels to integers
    df["label"] = df["label"].astype(int)

    # Remove duplicate examples
    df = df.drop_duplicates(subset=["text", "language"])

    return df.reset_index(drop=True)


if __name__ == "__main__":

    dataset_path = "dataset/misinformation.csv"

    try:
        data = prepare_dataset(dataset_path)

        print("\nDataset loaded successfully!")
        print("\nFirst five records:")
        print(data.head())

        print("\nDataset shape:", data.shape)

        print("\nLabel distribution:")
        print(data["label"].value_counts())

        print("\nLanguage distribution:")
        print(data["language"].value_counts())

    except Exception as error:
        print("Dataset preparation error:", error)