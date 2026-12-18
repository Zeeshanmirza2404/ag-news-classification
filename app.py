import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="NewsPulse | AG News Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "ag_news_model.pkl"

CATEGORIES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

CATEGORY_ICONS = {
    "World": "🌍",
    "Sports": "🏆",
    "Business": "📈",
    "Sci/Tech": "💻"
}

SAMPLE_NEWS = {
    "World": "The United Nations announced a new international agreement to support peace and cooperation between countries.",
    "Sports": "India defeated Australia in the final match to win the international cricket championship.",
    "Business": "The company reported higher quarterly profits as sales increased across its major markets.",
    "Sci/Tech": "Researchers have developed a new artificial intelligence system that can process information more efficiently."
}

# -------------------------------------------------
# Custom styling
# -------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f7fbfa;
        color: #173b3a;
    }
    [data-testid="stSidebar"] {
        background-color: #eaf5f3;
        border-right: 1px solid #d5e8e4;
    }
    [data-testid="stSidebar"] * {
        color: #173b3a;
    }
    .brand {
        font-size: 1.65rem;
        font-weight: 800;
        color: #087f75;
        letter-spacing: -0.5px;
        margin-bottom: 0;
    }
    .brand-caption {
        color: #52716d;
        font-size: 0.85rem;
        margin-top: -5px;
    }
    .main-title {
        color: #123f3b;
        font-size: 2.25rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #58736f;
        font-size: 1rem;
        margin-bottom: 1.4rem;
    }
    .info-card {
        background: #ffffff;
        border: 1px solid #dcebe8;
        border-radius: 14px;
        padding: 18px;
        min-height: 112px;
    }
    .info-label {
        color: #66817c;
        font-size: 0.85rem;
        margin-bottom: 6px;
    }
    .info-value {
        color: #087f75;
        font-size: 1.35rem;
        font-weight: 750;
    }
    div.stButton > button[kind="primary"] {
        background-color: #087f75;
        border: 1px solid #087f75;
        color: white;
        border-radius: 9px;
        font-weight: 650;
        min-height: 2.8rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #06685f;
        border-color: #06685f;
        color: white;
    }
    div[data-baseweb="select"] > div,
    .stTextArea textarea {
        border-radius: 9px;
    }
    .result-card {
        background: #e8f5f2;
        border: 1px solid #b9ded6;
        border-radius: 14px;
        padding: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------
# Load trained model
# -------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    model_error = None
except Exception as error:
    model = None
    model_error = str(error)

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
with st.sidebar:
    st.markdown('<p class="brand">📰 NewsPulse</p>', unsafe_allow_html=True)
    st.markdown('<p class="brand-caption">AG News Classification Studio</p>', unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["News Classifier", "Model Information", "About Project"],
        label_visibility="visible"
    )

    st.divider()
    st.markdown("### 🗂️ Categories")
    st.markdown("- 🌍 World")
    st.markdown("- 🏆 Sports")
    st.markdown("- 📈 Business")
    st.markdown("- 💻 Sci/Tech")

    st.divider()
    st.markdown("### 💡 Quick guidance")
    st.caption(
        "Paste a news headline or a short article, then select Predict Category. "
        "Use clear, news-related text for the best results."
    )

    st.divider()
    if model is not None:
        st.success("Model loaded successfully")
    else:
        st.error("Model file not found or could not be loaded")
        st.caption("Keep ag_news_model.pkl in the same folder as app.py.")

# -------------------------------------------------
# Main: News Classifier
# -------------------------------------------------
if page == "News Classifier":
    st.markdown('<div class="main-title">News Category Predictor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Discover the category of a news headline or article using machine learning.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            '<div class="info-card"><div class="info-label">PROJECT</div><div class="info-value">AG News</div><div>Text classification</div></div>',
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            '<div class="info-card"><div class="info-label">CATEGORIES</div><div class="info-value">4 Classes</div><div>World, Sports, Business, Sci/Tech</div></div>',
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            '<div class="info-card"><div class="info-label">ALGORITHM</div><div class="info-value">Naive Bayes</div><div>Trained ML pipeline</div></div>',
            unsafe_allow_html=True
        )

    st.write("")
    st.markdown("### ✍️ Enter your news text")
    st.caption("Type or paste a headline/article below. You can also load a sample.")

    sample_choice = st.selectbox(
        "Try an example",
        ["Choose a sample...", "World", "Sports", "Business", "Sci/Tech"]
    )

    if st.button("Load sample text", use_container_width=False):
        if sample_choice != "Choose a sample...":
            st.session_state["news_input"] = SAMPLE_NEWS[sample_choice]
        else:
            st.info("Please select a category first.")

    news_text = st.text_area(
        "News headline or article",
        key="news_input",
        height=160,
        placeholder="Example: The central bank announced a new policy to support economic growth..."
    )

    predict_clicked = st.button("🔍 Predict Category", type="primary", use_container_width=True)

    if predict_clicked:
        if not news_text.strip():
            st.warning("Please enter some news text before making a prediction.")
        elif model is None:
            st.error("The model could not be loaded. Check that ag_news_model.pkl is beside app.py.")
        else:
            predicted_label = int(model.predict([news_text])[0])
            predicted_category = CATEGORIES.get(predicted_label, str(predicted_label))

            st.markdown("---")
            st.markdown("### Prediction Result")
            st.markdown(
                f"""
                <div class="result-card">
                    <div style="color:#52716d;font-size:0.9rem;">PREDICTED CATEGORY</div>
                    <div style="font-size:1.8rem;font-weight:800;color:#087f75;">
                        {CATEGORY_ICONS.get(predicted_category, "📰")} {predicted_category}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([news_text])[0]
                class_labels = model.classes_

                probability_data = []
                for label, probability in zip(class_labels, probabilities):
                    label = int(label)
                    category = CATEGORIES.get(label, str(label))
                    probability_data.append({
                        "Category": category,
                        "Probability": float(probability)
                    })

                probability_df = pd.DataFrame(probability_data).sort_values(
                    "Probability", ascending=False
                )

                st.markdown("### Category probabilities")
                for _, row in probability_df.iterrows():
                    st.write(f"**{row['Category']}** — {row['Probability']:.1%}")
                    st.progress(float(row["Probability"]))

            st.caption("Prediction is generated by your trained AG News model.")

# -------------------------------------------------
# Model Information
# -------------------------------------------------
elif page == "Model Information":
    st.markdown('<div class="main-title">Model Information</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">A quick overview of the machine learning workflow behind NewsPulse.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Project workflow")
    st.markdown(
        """
        1. **Dataset:** AG News dataset with news text and category labels.
        2. **Preprocessing:** Lowercasing and removing URLs, HTML tags, punctuation and extra spaces.
        3. **Vectorization:** Bag of Words and TF-IDF were compared.
        4. **Classification:** Multinomial Naive Bayes was trained with both vectorization methods.
        5. **Evaluation:** The models were compared using accuracy, precision, recall, F1-score and confusion matrices.
        6. **Model selection:** The better-performing pipeline was saved and loaded by this application.
        """
    )

    st.markdown("### Categories")
    category_df = pd.DataFrame({
        "Label": [0, 1, 2, 3],
        "Category": ["World", "Sports", "Business", "Sci/Tech"]
    })
    st.dataframe(category_df, use_container_width=True, hide_index=True)

    st.markdown("### Prediction process")
    st.info(
        "The saved pipeline takes the entered text, applies its fitted vectorizer, "
        "and passes the numerical representation to the trained Naive Bayes classifier."
    )

    if model is not None:
        st.success("The saved model pipeline is currently available.")
    else:
        st.error("The saved model pipeline is not available. Check the model file location.")

# -------------------------------------------------
# About Project
# -------------------------------------------------
else:
    st.markdown('<div class="main-title">About NewsPulse</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">An end-to-end Natural Language Processing project.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Project objective")
    st.write(
        "NewsPulse classifies a news headline or article into one of four categories: "
        "World, Sports, Business or Sci/Tech. It demonstrates how text can be cleaned, "
        "converted into numerical features and classified using machine learning."
    )

    st.markdown("### Technologies used")
    st.markdown(
        """
        - Python
        - Pandas and NumPy
        - Regular Expressions
        - Scikit-learn
        - Bag of Words and TF-IDF
        - Multinomial Naive Bayes
        - Joblib
        - Streamlit
        """
    )

    st.markdown("### Project deliverables")
    st.markdown(
        """
        - Jupyter Notebook containing the complete NLP workflow
        - Saved model pipeline (`ag_news_model.pkl`)
        - Streamlit application (`app.py`)
        - Dependencies (`requirements.txt`)
        """
    )

    st.markdown("---")
    st.caption("NewsPulse | AG News Text Classification Project")
