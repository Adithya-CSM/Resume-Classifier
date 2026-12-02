import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import PyPDF2
from docx import Document


# IMPORTANT: Keep this function at module level and identical to the
# preprocessing function used when resume_classifier.pkl was created.
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


st.set_page_config(
    page_title="Resume Intelligence | Resume Classifier",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "resume_classifier.pkl"
    return joblib.load(model_path)


model = load_model()


def extract_text(uploaded_file):
    file_type = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if file_type == "pdf":
        reader = PyPDF2.PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if file_type == "docx":
        document = Document(uploaded_file)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    if file_type == "txt":
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    return ""


def get_ranked_categories(text, fitted_pipeline):
    """Return top categories and relative scores for the fitted classifier.

    The current saved model is LinearSVC. It has decision_function(), not
    predict_proba(). Softmax-normalized margins are shown as relative model
    scores, NOT calibrated probabilities or statistically reliable confidence.
    """
    vectorizer = fitted_pipeline.named_steps["tfidf"]
    classifier = fitted_pipeline.named_steps["classifier"]
    features = vectorizer.transform([text])
    classes = classifier.classes_

    if hasattr(classifier, "predict_proba"):
        raw_scores = classifier.predict_proba(features)[0]
        score_label = "Model probability"
        score_note = "The classifier provides probability estimates."
    elif hasattr(classifier, "decision_function"):
        raw_scores = np.asarray(classifier.decision_function(features))
        if raw_scores.ndim == 2:
            raw_scores = raw_scores[0]
        # Stable softmax gives an easy-to-read relative ranking. It is not calibration.
        shifted = raw_scores - np.max(raw_scores)
        exp_scores = np.exp(shifted)
        raw_scores = exp_scores / exp_scores.sum()
        score_label = "Relative match score"
        score_note = (
            "The saved model is Linear SVM, which does not provide calibrated "
            "probabilities. These percentages are normalized decision scores "
            "for comparing categories within this resume, not true probabilities."
        )
    else:
        raise TypeError(
            "The saved classifier supports neither predict_proba() nor decision_function()."
        )

    order = np.argsort(raw_scores)[::-1]
    ranked = pd.DataFrame(
        {
            "Job category": [str(classes[i]) for i in order],
            "Score (%)": [float(raw_scores[i] * 100) for i in order],
        }
    )
    return ranked, score_label, score_note


if "classification_history" not in st.session_state:
    st.session_state.classification_history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None


# Sidebar navigation and model details
with st.sidebar:
    st.title("📄 Resume Intelligence")
    st.caption("AI-assisted resume category prediction")
    page = st.radio("Navigation", ["Classify Resume", "Dashboard", "About the Model"])
    st.divider()
    st.markdown("**Model details**")
    st.write("Algorithm: Linear SVM")
    st.write("Text features: TF-IDF")
    st.write("Supported files: PDF, DOCX, TXT")
    st.caption("Predictions are decision-support suggestions, not hiring decisions.")


# Main header
st.title("Resume Classification System")
st.write("Extract resume text and identify the most relevant job category.")
st.divider()


if page == "Classify Resume":
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.subheader("Upload a resume")
        uploaded_file = st.file_uploader(
            "Choose a PDF, DOCX, or TXT file",
            type=["pdf", "docx", "txt"],
            help="For PDFs, use a text-based PDF rather than a scanned image PDF.",
        )

        if uploaded_file:
            st.success(f"Ready to analyze: {uploaded_file.name}")
            if st.button("Analyze resume", type="primary", use_container_width=True):
                with st.spinner("Extracting text and evaluating job categories..."):
                    try:
                        resume_text = extract_text(uploaded_file)
                        if not resume_text.strip():
                            st.error("No readable text was found. Try a text-based PDF, DOCX, or TXT file.")
                        else:
                            # The saved TF-IDF pipeline applies clean_text internally.
                            ranked, score_label, score_note = get_ranked_categories(resume_text, model)
                            result = {
                                "file_name": uploaded_file.name,
                                "predicted_category": ranked.iloc[0]["Job category"],
                                "top_score": ranked.iloc[0]["Score (%)"],
                                "ranked": ranked,
                                "score_label": score_label,
                                "score_note": score_note,
                                "word_count": len(resume_text.split()),
                                "character_count": len(resume_text),
                                "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                                "resume_text": resume_text,
                            }
                            st.session_state.last_result = result
                            st.session_state.classification_history.append(
                                {
                                    "Time": result["timestamp"],
                                    "File": result["file_name"],
                                    "Predicted category": result["predicted_category"],
                                    "Top score (%)": round(result["top_score"], 1),
                                }
                            )
                    except Exception as exc:
                        st.error(f"Could not analyze this file: {exc}")

    with right:
        st.subheader("How it works")
        st.markdown(
            "1. **Upload** a resume.\n"
            "2. **Extract** readable text from the document.\n"
            "3. **Transform** text using the saved TF-IDF pipeline.\n"
            "4. **Predict** and rank the most relevant job categories."
        )
        st.info("Your resume text is processed by the local app. The saved model handles text preprocessing internally.")

    result = st.session_state.last_result
    if result:
        st.divider()
        st.subheader("Analysis result")
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Predicted category", result["predicted_category"])
        metric2.metric(result["score_label"], f"{result['top_score']:.1f}%")
        metric3.metric("Resume word count", f"{result['word_count']:,}")

        st.caption(result["score_note"])
        top_three = result["ranked"].head(3).copy()
        st.markdown("#### Top 3 matching job categories")
        chart_data = top_three[["Job category", "Score (%)"]]
        st.bar_chart(chart_data, x="Job category", y="Score (%)", horizontal=True)
        st.dataframe(
            top_three.style.format({"Score (%)": "{:.1f}%"}),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("View extracted resume text"):
            st.text_area("Extracted text", result["resume_text"], height=260, disabled=True)


elif page == "Dashboard":
    history = pd.DataFrame(st.session_state.classification_history)
    st.subheader("Activity overview")

    if history.empty:
        st.info("No resumes have been classified in this session yet. Go to **Classify Resume** to analyze your first resume.")
    else:
        total = len(history)
        unique_categories = history["Predicted category"].nunique()
        average_score = history["Top score (%)"].mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Resumes analyzed", total)
        m2.metric("Categories predicted", unique_categories)
        m3.metric("Average top score", f"{average_score:.1f}%")

        chart_col, table_col = st.columns([1, 1], gap="large")
        with chart_col:
            st.markdown("#### Predicted category distribution")
            category_counts = (
                history["Predicted category"]
                .value_counts()
                .rename_axis("Category")
                .reset_index(name="Resumes")
            )
            st.bar_chart(category_counts, x="Category", y="Resumes", horizontal=True)
        with table_col:
            st.markdown("#### Recent classifications")
            st.dataframe(history.iloc[::-1], use_container_width=True, hide_index=True)

        csv_data = history.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download classification history (CSV)",
            data=csv_data,
            file_name="resume_classification_history.csv",
            mime="text/csv",
        )
        if st.button("Clear session history"):
            st.session_state.classification_history = []
            st.session_state.last_result = None
            st.rerun()


else:
    st.subheader("About this project")
    st.markdown(
        "This application uses the trained **TF-IDF + Linear SVM** pipeline from "
        "the Resume Classification notebook. The notebook compares multiple "
        "classifiers and selects Linear SVM as its top-ranked model."
    )
    st.markdown("#### Categories in the trained model")
    classes = model.named_steps["classifier"].classes_
    st.write(pd.DataFrame({"Available job categories": classes}))
    st.markdown("#### Important note about scores")
    st.warning(
        "Linear SVM does not natively return class probabilities. The displayed "
        "percentages are normalized decision scores used to rank categories. "
        "They should not be interpreted as calibrated confidence or the chance "
        "that a category is correct."
    )
