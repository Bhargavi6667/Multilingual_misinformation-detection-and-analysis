
import csv
import os
import pandas as pd

LABEL_MAP = {
    "true": 0,
    "false": 1
}

FILES = {
    "train": "dataset/train.all.tsv",
    "dev": "dataset/dev.all.tsv",
    "test": "dataset/test.all.tsv"
}

OUTPUT_FOLDER = "dataset/processed"


def convert_file(input_path, output_path):

    records = []
    irregular_count = 0
    excluded_count = 0

    with open(input_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        header = next(reader)

        for row in reader:

            # Ignore incorrectly structured rows for this baseline
            if len(row) != 17:
                irregular_count += 1
                continue

            language = row[0].strip().lower()
            domain = row[1].strip()
            claim = row[15].strip()
            original_label = row[16].strip().lower()

            # Keep only clear true/false verdicts
            if original_label not in LABEL_MAP or not claim:
                excluded_count += 1
                continue

            records.append({
                "text": claim,
                "label": LABEL_MAP[original_label],
                "language": language,
                "domain": domain,
                "original_label": original_label
            })

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\nOutput:", output_path)
    print("Records retained:", len(df))
    print("Irregular rows skipped:", irregular_count)
    print("Other labels excluded:", excluded_count)
    print("\nLabel distribution:")
    print(df["original_label"].value_counts())
    print("\nLanguage distribution:")
    print(df["language"].value_counts())


if __name__ == "__main__":

    for split, input_path in FILES.items():

        output_path = os.path.join(
            OUTPUT_FOLDER,
            split + ".csv"
        )

        print("\n" + "=" * 50)
        print("Processing:", split)
        print("=" * 50)

        convert_file(input_path, output_path)

    print("\nAll three dataset files created successfully!")
