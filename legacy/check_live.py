"""Score last week's production deliveries and compare with what actually happened."""
import pandas as pd
from sklearn.metrics import roc_auc_score

from serve import predict

df = pd.read_csv("data/production_week1.csv")
df["p_late"] = [predict(r) for r in df.to_dict("records")]

auc = roc_auc_score(df["late"], df["p_late"])
low = df[df["p_late"] < 0.15]
print(f"deliveries: {len(df)}   actually late: {df.late.mean():.1%}")
print(f"live AUC: {auc:.3f}")
print(f"marked low risk (<15%): {len(low)}, of which late: {low.late.mean():.1%}")
