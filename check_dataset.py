
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/landmarks.csv")

# Display dataset information
print("Dataset shape:", df.shape)

print("\nSamples collected for each letter:")
print(df["label"].value_counts().sort_index())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nFirst five rows:")
print(df.head())
