import io, os
import pandas as pd
from PIL import Image

PARQUET = r"C:\model ml\validation-00000-of-00001.parquet"
OUT = r"C:\model ml\test_hf"
N = 6   # images par classe

df = pd.read_parquet(PARQUET)
print("Colonnes :", df.columns.tolist(), "| lignes :", len(df))

img_col, label_col = "image", "label"   # à adapter si les noms de colonnes sont différents
print(df[label_col].value_counts().sort_index())

for lab, group in df.groupby(label_col):
    folder = os.path.join(OUT, f"label_{lab}")
    os.makedirs(folder, exist_ok=True)
    for i, (_, row) in enumerate(group.sample(min(N, len(group)), random_state=0).iterrows()):
        data = row[img_col]
        raw = data["bytes"] if isinstance(data, dict) else data
        Image.open(io.BytesIO(raw)).convert("RGB").save(
            os.path.join(folder, f"label_{lab}_{i+1:02d}.jpg"))
print("Terminé :", OUT)