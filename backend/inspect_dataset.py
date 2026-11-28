import csv
import os
from collections import Counter

files = [
    "dataset/train.all.tsv",
    "dataset/dev.all.tsv",
    "dataset/test.all.tsv"
]

EXPECTED_COLUMNS = 17

for file_path in files:

    print("\n" + "=" * 65)
    print("FILE:", file_path)
    print("=" * 65)

    if not os.path.exists(file_path):
        print("File not found!")
        continue

    language_counts = Counter()
    label_counts = Counter()
    row_lengths = Counter()

    valid_rows = 0
    invalid_rows = 0

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:

        reader = csv.reader(file, delimiter="\t")

        header = next(reader)

        print("\nExpected columns:", len(header))

        for line_number, row in enumerate(reader, start=2):

            row_lengths[len(row)] += 1

            if len(row) == EXPECTED_COLUMNS:

                valid_rows += 1

                language_counts[row[0]] += 1
                label_counts[row[16]] += 1

            else:

                invalid_rows += 1

                if invalid_rows <= 3:
                    print("\nIrregular record at line:", line_number)
                    print("Number of fields:", len(row))
                    print("Last 8 fields:", row[-8:])

    print("\nTotal valid rows:", valid_rows)
    print("Total irregular rows:", invalid_rows)

    print("\nRow length distribution:")
    print(row_lengths)

    print("\nLanguage distribution:")
    print(language_counts)

    print("\nLabel distribution:")
    print(label_counts)