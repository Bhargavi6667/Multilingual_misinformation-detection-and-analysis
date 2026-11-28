import pandas as pd
import os

files = [
    "dataset/processed/train.csv",
    "dataset/processed/dev.csv",
    "dataset/processed/test.csv"
]

for file_path in files:

    print("\n" + "=" * 50)
    print("FILE:", file_path)
    print("=" * 50)

    if not os.path.exists(file_path):
        print("File not found!")
        continue

    df = pd.read_csv(file_path)

    print("\nDataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nLanguage distribution:")
    print(df["language"].value_counts())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nEmpty text records:", (df["text"].str.strip() == "").sum())