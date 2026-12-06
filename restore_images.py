import io, os
import pandas as pd
from PIL import Image

PARQUET = r"C:\model ml\validation-00000-of-00001.parquet"
TEST_DIR = r"C:\model ml\test_hf"
N = 6

# image à restaurer -> dossier de classe
TO_RESTORE = {
    "label_1_04.jpg": "cardboard",
    "label_4_03.jpg": "metal",
    "label_4_05.jpg": "metal",
}
CHECK = ("label_4_01.jpg", "metal")   # image déjà présente, sert à vérifier

df = pd.read_parquet(PARQUET)

def encode(row):
    data = row["image"]
    raw = data["bytes"] if isinstance(data, dict) else data
    buf = io.BytesIO()
    Image.open(io.BytesIO(raw)).convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()

regen = {}
for lab, group in df.groupby("label"):
    for i, (_, row) in enumerate(group.sample(min(N, len(group)), random_state=0).iterrows()):
        regen[f"label_{lab}_{i+1:02d}.jpg"] = encode(row)

# vérification : on doit retrouver exactement la même image qu'avant
name, cls = CHECK
existing = open(os.path.join(TEST_DIR, cls, name), "rb").read()
if existing != regen[name]:
    raise SystemExit("ERREUR : les images régénérées ne correspondent pas aux anciennes. "
                     "Arrêt sans rien copier.")
print("Vérification OK :", name, "identique à l'original")

for fname, cls in TO_RESTORE.items():
    dest = os.path.join(TEST_DIR, cls, fname)
    if os.path.exists(dest):
        print("Déjà présent :", dest)
        continue
    open(dest, "wb").write(regen[fname])
    print("Restauré :", dest)