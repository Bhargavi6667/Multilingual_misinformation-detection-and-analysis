import pandas as pd

df = pd.read_csv("dataset/processed/test.csv")

distribution = pd.crosstab(
    df["language"],
    df["label"]
)

distribution = distribution.rename(
    columns={
        0: "Credible",
        1: "Misinformation"
    }
)

print("\nLANGUAGE-WISE CLASS DISTRIBUTION")
print(distribution)

print("\nTOTALS")
print(distribution.sum(axis=0))