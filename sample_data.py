import pandas as pd

# load data
df = pd.read_csv("data/universe1.csv")

# randomly sample 500 unique tradingitemid
sampled_ids = df["tradingitemid"].drop_duplicates().sample(n=500, random_state=42)

# filter the dataframe
df_sampled = df[df["tradingitemid"].isin(sampled_ids)]

# optional: reset index
df_sampled = df_sampled.reset_index(drop=True)

df_sampled.to_csv("data/universe1_sampled.csv", index=False)
