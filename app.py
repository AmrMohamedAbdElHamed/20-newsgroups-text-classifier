import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.preprocess import clean_text

st.set_page_config(page_title="20 Newsgroups Classifier", page_icon="📰", layout="wide")

@st.cache_resource
def load_artifacts():
    return joblib.load("models/newsgroup_classifier.joblib")

artifacts = load_artifacts()
target_names = artifacts["target_names"]

SAMPLE_TEXTS = {
    "Custom Input (Write your own)": "",
    "🚀 Space & Astronomy (sci.space)": (
        "NASA engineers confirmed that the James Webb Space Telescope detected new atmospheric "
        "signatures on a distant exoplanet orbiting a red dwarf star."
    ),
    "🏒 Sports & Hockey (rec.sport.hockey)": (
        "The team scored two power-play goals in the third period, and the goaltender stopped "
        "38 shots to clinch the playoff series in overtime."
    ),
    "💻 Computer Graphics (comp.graphics)": (
        "I am looking for an open-source library to render 3D polygon meshes with ray tracing "
        "and export textures in PNG format."
    ),
    "🩺 Medicine & Health (sci.med)": (
        "Clinical trials showed that patients taking the prescribed dosage experienced reduced "
        "inflammation and no significant cardiovascular side effects."
    ),
}

st.title("📰 20 Newsgroups Topic Classifier")
st.markdown(
    "Classify news articles, emails, and forum posts into **20 topical categories** using "
    "**TF-IDF** paired with **Linear SVM** or **Multinomial Naive Bayes**."
)

col1, col2 = st.columns([1, 2])
with col1:
    model_choice = st.radio("Select Classifier:", ["Linear SVM (C=2.0)", "Multinomial Naive Bayes (alpha=0.01)"])
    preset = st.selectbox("Try a sample document:", list(SAMPLE_TEXTS.keys()))

with col2:
    user_text = st.text_area(
        "Document Text:",
        value=SAMPLE_TEXTS[preset],
        height=180,
        placeholder="Paste an English news snippet, email, or technical post here..."
    )

if st.button("Classify Document", type="primary"):
    if not user_text.strip():
        st.warning("Please enter or select some text first.")
    else:
        cleaned = clean_text(user_text)
        pipeline = artifacts["svm_pipeline"] if "SVM" in model_choice else artifacts["nb_pipeline"]
        tfidf = pipeline.named_steps["tfidf"]
        clf = pipeline.named_steps["clf"]

        pred_idx = pipeline.predict([cleaned])[0]
        pred_label = target_names[pred_idx]

        # Compute confidence / softmax-normalized scores
        if hasattr(clf, "predict_proba"):
            scores = pipeline.predict_proba([cleaned])[0]
        else:
            decision = pipeline.decision_function([cleaned])[0]
            exp_scores = np.exp(decision - np.max(decision))
            scores = exp_scores / exp_scores.sum()

        top3_idx = np.argsort(scores)[::-1][:3]

        st.success(f"**Predicted Category:** `{pred_label}`")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.subheader("Top-3 Confidence Scores")
            top_df = pd.DataFrame({
                "Category": [target_names[i] for i in top3_idx],
                "Confidence (%)": [round(float(scores[i]) * 100, 2) for i in top3_idx]
            }).set_index("Category")
            st.bar_chart(top_df)

        with res_col2:
            st.subheader("Key TF-IDF Terms Detected")
            vec = tfidf.transform([cleaned])
            feature_names = np.array(tfidf.get_feature_names_out())
            nonzero_idx = vec.nonzero()[1]
            if len(nonzero_idx) > 0:
                weights = vec.data
                sorted_terms = nonzero_idx[np.argsort(weights)[::-1][:8]]
                kw_df = pd.DataFrame({
                    "Term / N-gram": feature_names[sorted_terms],
                    "TF-IDF Weight": np.round(weights[np.argsort(weights)[::-1][:8]], 4)
                })
                st.dataframe(kw_df, hide_index=True, use_container_width=True)
            else:
                st.info("No known vocabulary terms matched after cleaning.")