import io, os
import pandas as pd
from PIL import Image

PARQUET = r"C:\model ml\train-00000-of-00001.parquet"
LABEL = 7        # label « Trash » d'après la page ; vérifiez avec le comptage affiché
N = 15
OUT = r"C:\model ml\test_hf\trash"

df = pd.read_parquet(PARQUET)
print("Colonnes :", df.columns.tolist(), "| lignes :", len(df))
print(df["label"].value_counts().sort_index())

sub = df[df["label"] == LABEL]
print("Images du label", LABEL, ":", len(sub))
os.makedirs(OUT, exist_ok=True)
for i, (_, row) in enumerate(sub.sample(min(N, len(sub)), random_state=0).iterrows()):
    data = row["image"]
    raw = data["bytes"] if isinstance(data, dict) else data
    Image.open(io.BytesIO(raw)).convert("RGB").save(os.path.join(OUT, f"trash_{i+1:02d}.jpg"))
print("Terminé :", OUT)