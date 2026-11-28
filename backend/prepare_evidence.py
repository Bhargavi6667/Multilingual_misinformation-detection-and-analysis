
import csv
import pandas as pd
import os

INPUT_FILES = [
    "dataset/train.all.tsv"
]

OUTPUT_FILE = "dataset/evidence.csv"


def extract_evidence():

    records = []

    for file_path in INPUT_FILES:

        print("Processing:", file_path)

        with open(
            file_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.reader(file, delimiter="\t")
            header = next(reader)

            for row in reader:

                # Only process correctly structured records
                if len(row) != 17:
                    continue

                language = row[0].strip().lower()
                domain = row[1].strip()

                # Evidence fields are columns 3 to 7
                evidence_fields = row[2:7]

                # Source links are columns 8 to 12
                source_fields = row[7:12]

                for evidence, source in zip(
                    evidence_fields,
                    source_fields
                ):

                    evidence = evidence.strip()
                    source = source.strip()

                    if not evidence or evidence.lower() == "none":
                        continue

                    if not source or source.lower() == "none":
                        continue

                    records.append({
                        "evidence_text": evidence,
                        "source": source,
                        "language": language,
                        "domain": domain
                    })

    df = pd.DataFrame(records)

    if not df.empty:
        df = df.drop_duplicates(
            subset=["evidence_text", "source"]
        )

    os.makedirs("dataset", exist_ok=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nEvidence extraction completed!")
    print("Total evidence records:", len(df))
    print("Output file:", OUTPUT_FILE)

    if not df.empty:
        print("\nLanguage distribution:")
        print(df["language"].value_counts())

        print("\nFirst five records:")
        print(df.head())


if __name__ == "__main__":
    extract_evidence()
