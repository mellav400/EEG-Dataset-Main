import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv('../Data/F_Relax_A_feature.csv')

print(df.shape)
print(df.head())

print(df.isnull().sum())
 
df =df.drop(columns=["Unnamed: 0"])

stress_counts = df["Stress_level"].value_counts()



plt.bar(stress_counts.index.astype(str),stress_counts.values)
plt.xlabel("Stress Level")
plt.ylabel("Jumlah data")
plt.title("Distribusi Tingkat Stress")
plt.show()