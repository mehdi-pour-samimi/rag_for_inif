# pandas
import pandas as pd


df = pd.read_csv('knowledge.csv', usecols=[1, 2])
df.to_csv('output.csv', index=False)

df = pd.read_csv('output.csv')
sample = df.sample(n=20, random_state=42)   # random_state for reproducibility
sample.to_csv('evaluation.csv', index=False)