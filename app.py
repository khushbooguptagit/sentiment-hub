"""Streamlit web app for Sentiment Analysis (Positive / Neutral / Negative)."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model" / "sentiment_model.pkl"

SENTIMENT_META = {
    "positive": {"label": "Positive", "emoji": "😊", "color": "green"},
    "neutral": {"label": "Neutral", "emoji": "😐", "color": "blue"},
    "negative": {"label": "Negative", "emoji": "😞", "color": "red"},
}

EXAMPLE_TEXTS = {
    "Positive example": "I really love this app, it is fast and super easy to use!",
    "Neutral example": "The package arrived on Tuesday and matches the description.",
    "Negative example": "Terrible quality, it stopped working after just two days.",
}


@st.cache_resource
def load_model():
    """Load the saved ML pipeline once and reuse it across interactions."""
    return joblib.load(MODEL_PATH)


def main() -> None:
    st.set_page_config(
        page_title="Sentiment Analysis App",
        page_icon="💬",
        layout="centered",
    )

    st.title("💬 Sentiment Analysis App")
    st.write(
        "Type a sentence or review below, and the Machine Learning model will predict "
        "whether its sentiment is **Positive**, **Neutral**, or **Negative**."
    )

    # Sidebar with beginner-friendly overview
    with st.sidebar:
        st.header("How it works")
        st.markdown(
            "1. **TF-IDF** converts your text into numbers.\n"
            "2. **Logistic Regression** predicts the sentiment.\n"
            "3. **Confidence scores** show how sure the model is for each class."
        )
        st.divider()
        st.caption("Built with Python, scikit-learn, and Streamlit.")

    # Check if the model file exists
    if not MODEL_PATH.exists():
        st.error(
            "Trained model not found! Please run `python train.py` first "
            "to create `model/sentiment_model.pkl`."
        )
        st.stop()

    model = load_model()

    # Initialize session state for text input
    if "user_text" not in st.session_state:
        st.session_state.user_text = ""

    # Quick example buttons
    st.caption("Try an example:")
    cols = st.columns(3)
    for col, (btn_label, example_sentence) in zip(cols, EXAMPLE_TEXTS.items()):
        if col.button(btn_label, use_container_width=True):
            st.session_state.user_text = example_sentence

    # Main input box
    user_text = st.text_area(
        "Enter your text:",
        key="user_text",
        height=130,
        placeholder="Example: The product quality is great and shipping was very fast!",
    )

    if st.button("Analyze Sentiment", type="primary"):
        cleaned_text = user_text.strip()
        if not cleaned_text:
            st.warning("Please enter a sentence before clicking Analyze.")
            return

        # Predict class and probabilities
        prediction = model.predict([cleaned_text])[0]
        probabilities = model.predict_proba([cleaned_text])[0]
        class_labels = model.classes_

        scores = {label: float(prob) for label, prob in zip(class_labels, probabilities)}
        confidence = scores.get(prediction, 0.0)
        meta = SENTIMENT_META.get(
            prediction,
            {"label": prediction.title(), "emoji": "🔎", "color": "gray"},
        )

        st.divider()
        st.subheader("Result")

        if prediction == "positive":
            st.success(f"{meta['emoji']} **{meta['label']}** ({confidence:.1%} confidence)")
        elif prediction == "negative":
            st.error(f"{meta['emoji']} **{meta['label']}** ({confidence:.1%} confidence)")
        else:
            st.info(f"{meta['emoji']} **{meta['label']}** ({confidence:.1%} confidence)")

        # Probability breakdown chart
        st.subheader("Confidence Breakdown")
        ordered_labels = ["positive", "neutral", "negative"]
        chart_df = pd.DataFrame(
            {
                "Sentiment": [lbl.title() for lbl in ordered_labels],
                "Confidence (%)": [round(scores.get(lbl, 0.0) * 100, 1) for lbl in ordered_labels],
            }
        ).set_index("Sentiment")

        st.bar_chart(chart_df)

        for lbl in ordered_labels:
            prob = scores.get(lbl, 0.0)
            st.write(f"**{lbl.title()}:** {prob:.1%}")
            st.progress(prob)


if __name__ == "__main__":
    main()
