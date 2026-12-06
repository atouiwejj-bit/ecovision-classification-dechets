import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)

st.set_page_config(page_title="EcoVision", page_icon="♻️")
st.title("♻️ EcoVision – Classification des déchets")
st.write("Envoyez une photo d'un déchet : le modèle prédit sa catégorie.")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("C_effnetb0_opt.keras")
    with open("class_names.json") as f:
        classes = json.load(f)
    return model, classes

model, class_names = load_model()

file = st.file_uploader("Choisir une image", type=["jpg", "jpeg", "png"])
if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Image envoyée", use_container_width=True)

    # Le modèle contient sa propre normalisation : on lui donne des pixels 0-255
    x = np.array(image.resize(IMG_SIZE), dtype="float32")[None, ...]
    probs = model.predict(x, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]

    st.subheader(f"Résultat : {class_names[top[0]]} ({probs[top[0]]:.1%})")
    for i in top:
        st.progress(float(probs[i]), text=f"{class_names[i]} : {probs[i]:.1%}")
    if probs[top[0]] < 0.6:
        st.warning("Confiance faible : essayez une photo plus nette, sur fond uniforme.")
