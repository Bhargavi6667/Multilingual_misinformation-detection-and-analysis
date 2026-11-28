
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EVIDENCE_PATH = "dataset/evidence.csv"

# Load evidence records
evidence_df = pd.read_csv(EVIDENCE_PATH)

evidence_df = evidence_df.dropna(
    subset=["evidence_text", "language"]
).copy()

evidence_df["evidence_text"] = (
    evidence_df["evidence_text"].astype(str).str.strip()
)

evidence_df["language"] = (
    evidence_df["language"].astype(str).str.lower().str.strip()
)

evidence_df = evidence_df[
    evidence_df["evidence_text"] != ""
].reset_index(drop=True)


# Create a smaller, faster character-level TF-IDF index
vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    max_features=50000,
    min_df=2,
    sublinear_tf=True,
    dtype="float32"
)

print("Building evidence search index...")

evidence_matrix = vectorizer.fit_transform(
    evidence_df["evidence_text"]
)

print("Evidence search index ready!")


def search_evidence(query, language_code, top_k=5):

    query = str(query).strip()
    language_code = str(language_code).lower().strip()

    if not query:
        return []

    # Filter evidence by language
    language_indices = evidence_df.index[
        evidence_df["language"] == language_code
    ].to_numpy()

    if len(language_indices) == 0:
        return []

    # Convert query into TF-IDF features
    query_vector = vectorizer.transform([query])

    # Compare only with evidence in the requested language
    language_matrix = evidence_matrix[language_indices]

    scores = cosine_similarity(
        query_vector,
        language_matrix
    ).flatten()

    # Get the highest scoring results
    ranked_positions = scores.argsort()[::-1][:top_k]

    results = []

    for position in ranked_positions:

        score = float(scores[position])

        if score <= 0:
            continue

        index = language_indices[position]
        record = evidence_df.iloc[index]

        results.append({
            "evidence_text": record["evidence_text"],
            "source": record.get("source", ""),
            "domain": record.get("domain", ""),
            "language": record["language"],
            "similarity_score": round(score * 100, 2)
        })

    return results


if __name__ == "__main__":

    print("\nEvidence retrieval module loaded successfully!")
    print("Total evidence records:", len(evidence_df))

    sample = evidence_df.iloc[0]

    print("\nTesting evidence retrieval...")
    print("Language:", sample["language"])
    print("Search text:", sample["evidence_text"][:150])

    results = search_evidence(
        sample["evidence_text"],
        sample["language"]
    )

    print("\nRetrieved evidence:")

    for number, result in enumerate(results, start=1):

        print(f"\nResult {number}")
        print("Evidence:", result["evidence_text"][:200])
        print("Source:", result["source"])
        print("Similarity:", result["similarity_score"], "%")
