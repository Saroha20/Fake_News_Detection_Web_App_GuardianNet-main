import streamlit as st
import joblib
import os
import numpy as np
from preprocess import clean_text

# --- Load models safely (local version) ---
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# Fallback check if the folder doesn’t exist
if not os.path.exists(MODEL_DIR):
    st.error(f"❌ Model folder not found at {MODEL_DIR}")
else:
    st.write(f"✅ Loading models from: {MODEL_DIR}")

# Function to find and load a file by possible names
def load_model(possible_names):
    for name in possible_names:
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            return joblib.load(path)
    raise FileNotFoundError(f"None of these files found: {possible_names}")

# Try loading available files
vec = load_model(["tfidf_vectorizer_xgb.joblib", "tfidf_vectorizer.joblib"])
model = load_model(["xgb_model.joblib", "logreg_model.joblib"])
le = load_model(["label_encoder.joblib"])

# --- Streamlit UI ---
st.title('🛡️ GuardianNet — Cyberbullying & Hate Speech Detection')
st.markdown("### Powered by XGBoost + TF-IDF")

text = st.text_area('✏️ Enter a message or post to classify:', value='I hate you!')

if st.button('🔍 Predict'):
    with st.spinner("Analyzing..."):
        txt = clean_text(text)
        X = vec.transform([txt])
        probs = model.predict_proba(X)[0]
        idx = int(np.argmax(probs))
        st.success(f"Predicted label: **{le.inverse_transform([idx])[0]}**")
        st.info(f"Confidence: {float(probs[idx])*100:.2f}%")

        st.write("### Class probabilities:")
        for lbl, p in zip(le.classes_, probs):
            st.write(f"- {lbl}: {p:.3f}")

st.caption("Developed by Rupesh Saroha — GuardianNet 🔰")
