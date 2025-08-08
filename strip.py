import pandas as pd

# Input and output file names
input_csv = "grid_150_adj.csv"       # your existing CSV
output_csv = "grid_150_adj_min.csv"       # stripped CSV

# Columns to keep
cols_to_keep = ["latitude", "longitude", "pop_3"]

# Read CSV and keep only the needed columns
df = pd.read_csv(input_csv, usecols=cols_to_keep)

# Save to new CSV
df.to_csv(output_csv, index=False)

print(f"Stripped CSV saved to {output_csv} with {len(df)} rows.")
