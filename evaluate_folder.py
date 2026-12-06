import json, os
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

MODEL = "C_effnetb0_opt.keras"
TEST_DIR = "test_hf"

names = json.load(open("class_names.json"))
model = tf.keras.models.load_model(MODEL)

rows = []
for cls in sorted(os.listdir(TEST_DIR)):
    folder = os.path.join(TEST_DIR, cls)
    if not os.path.isdir(folder):
        continue
    if cls not in names:
        print("Dossier ignoré (nom de classe inconnu) :", cls)
        continue
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = Image.open(os.path.join(folder, f)).convert("RGB").resize((224, 224))
        p = model.predict(np.array(img, dtype="float32")[None], verbose=0)[0]
        rows.append({"image": f, "vraie": cls,
                     "predite": names[int(p.argmax())],
                     "confiance": round(float(p.max()), 3)})

df = pd.DataFrame(rows)
df["correct"] = df["vraie"] == df["predite"]
df.to_csv("resultats_test.csv", index=False)

print(df.to_string())
print("\nTaux de réussite global :", round(df["correct"].mean(), 3), "sur", len(df), "images")
print("\nPar classe :\n", df.groupby("vraie")["correct"].mean().round(3))
print("\nImages avec confiance < 0.6 :", int((df["confiance"] < 0.6).sum()))