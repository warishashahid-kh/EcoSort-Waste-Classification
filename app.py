
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import time
import tempfile
import os

from pathlib import Path
from PIL import Image
from datetime import datetime

import onnxruntime as ort

@st.cache_resource
def get_feature_session():
    return ort.InferenceSession(
        str(BASE / "improved" / "mobilenetv2.onnx"),
        providers=["CPUExecutionProvider"]
    )

def preprocess_image(path):
    with Image.open(path) as img:
        img = img.convert("RGB").resize((224, 224), Image.Resampling.NEAREST)
        return np.asarray(img, dtype=np.float32) / 127.5 - 1.0

def extract_combined_features(image):
    session = get_feature_session()
    return session.run(None, {
        session.get_inputs()[0].name: image[None, ...]
    })[0].reshape(-1)


BASE = Path(__file__).resolve().parent

# ----------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------

st.set_page_config(
    page_title="EcoSort AI",
    page_icon="♻️",
    layout="wide"
)

# ----------------------------------------
# WEBSITE DESIGN
# ----------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f1f8f3;
    color: #173b28;
}

[data-testid="stSidebar"] {
    background-color: #123d29;
}

[data-testid="stSidebar"] * {
    color: white;
}

h1, h2, h3 {
    color: #176b3a;
}

.hero {
    background: linear-gradient(
        120deg, #123d29, #299653
    );
    padding: 45px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    font-size: 18px;
    color: #e0f5e7;
}

.result-card {
    background-color: #dff3e4;
    border-left: 7px solid #218c4c;
    padding: 25px;
    border-radius: 12px;
    margin: 15px 0;
}

.stButton > button {
    background-color: #218c4c;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    padding: 12px 25px;
    width: 100%;
}

.stButton > button:hover {
    background-color: #145c32;
    color: white;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #d7e8dc;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------------
# LOAD TRAINED MODEL
# ----------------------------------------

@st.cache_resource
def load_resources():

    model = joblib.load(
        BASE / "improved" / "best_model.pkl"
    )

    scaler = joblib.load(
        BASE / "improved" / "feature_scaler.pkl"
    )

    encoder = joblib.load(
        BASE / "improved" / "label_encoder.pkl"
    )

    with open(
        BASE / "improved" / "model_info.json",
        encoding="utf-8"
    ) as f:
        model_info = json.load(f)

    with open(
        BASE / "improved" / "waste_information.json",
        encoding="utf-8"
    ) as f:
        waste_info = json.load(f)

    return model, scaler, encoder, model_info, waste_info


try:
    model, scaler, encoder, model_info, waste_info = load_resources()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# ----------------------------------------
# SESSION STATE
# ----------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ----------------------------------------
# WASTE CATEGORY ICONS
# ----------------------------------------

icons = {
    "cardboard": "📦",
    "glass": "🍾",
    "metal": "🥫",
    "paper": "📄",
    "plastic": "🧴",
    "trash": "🗑️"
}

# ----------------------------------------
# PREDICTION FUNCTION
# ----------------------------------------

def predict_waste(uploaded_file):

    start = time.perf_counter()

    if uploaded_file.size > 10 * 1024 * 1024:
        raise ValueError("Maximum image size is 10 MB.")

    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix not in [".jpg", ".jpeg", ".png"]:
        raise ValueError("Unsupported image format.")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            temp.write(uploaded_file.getvalue())
            temp_path = temp.name

        with Image.open(temp_path) as check_image:

            if check_image.width * check_image.height > 20000000:
                raise ValueError("Image resolution is too large.")

            check_image.verify()

        image = preprocess_image(temp_path)

        features = extract_combined_features(image)

        features = np.asarray(
            features,
            dtype=np.float32
        ).reshape(1, -1)

        if features.shape[1] != scaler.n_features_in_:
            raise ValueError("Feature count mismatch.")

        if not np.isfinite(features).all():
            raise ValueError("Invalid feature values.")

        scaled_features = scaler.transform(features)

        prediction = model.predict(scaled_features)[0]

        category = str(
            encoder.inverse_transform([prediction])[0]
        )

        information = waste_info.get(category, {})

        elapsed = time.perf_counter() - start

        return {
            "Image": uploaded_file.name,
            "Category": category,
            "Waste Type": information.get(
                "category", "Not available"
            ),
            "Description": information.get(
                "description", ""
            ),
            "Recommended Bin": information.get(
                "bin", "Check local disposal rules"
            ),
            "Recommendation": information.get(
                "recommendation", ""
            ),
            "Features": features.shape[1],
            "Processing Time": round(elapsed, 4),
            "Date": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

# ----------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------

with st.sidebar:

    st.title("♻️ EcoSort AI")

    st.caption(
        "Intelligent Waste Classification"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "🔍 Waste Classifier",
            "📊 Model Analytics",
            "📋 Prediction History",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.success("ML Model Loaded")

    st.write(
        "Algorithm:",
        type(model).__name__
    )

    st.write(
        "Features:",
        scaler.n_features_in_
    )

    st.caption(
        "Machine Learning Semester Project"
    )

    st.caption("Air University")

# ========================================
# HOME PAGE
# ========================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>♻️ EcoSort AI</h1>
        <p>
        Smarter Waste Classification.
        A Cleaner Environment.
        </p>
        <p>
        An intelligent machine learning system
        for identifying waste materials and
        providing responsible disposal guidance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Original Dataset Images", "2,527")
    c2.metric("Waste Categories", len(encoder.classes_))
    c3.metric("Extracted Features", scaler.n_features_in_)
    c4.metric("Compared Algorithms", "2")

    st.subheader("Supported Waste Categories")

    columns = st.columns(3)

    for i, category in enumerate(encoder.classes_):

        category = str(category)

        with columns[i % 3]:

            with st.container(border=True):

                st.title(
                    icons.get(category, "♻️")
                )

                st.subheader(category.title())

                st.write(
                    waste_info.get(
                        category, {}
                    ).get("description", "")
                )

    st.divider()

    st.subheader("How EcoSort AI Works")

    c1, c2, c3, c4 = st.columns(4)

    c1.info("1. Upload Image")
    c2.info("2. Extract Features")
    c3.info("3. ML Classification")
    c4.info("4. Disposal Guidance")

    st.info(
        "Open Waste Classifier from the sidebar "
        "to start classifying images."
    )

# ========================================
# WASTE CLASSIFIER PAGE
# ========================================

elif page == "🔍 Waste Classifier":

    st.title("🔍 Smart Waste Classifier")

    st.write(
        "Upload an image of a single waste item "
        "to identify its predicted category."
    )

    uploaded_file = st.file_uploader(
        "Upload waste image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        left, right = st.columns(2)

        with left:

            st.subheader("Uploaded Image")

            if uploaded_file.size <= 10 * 1024 * 1024:

                try:
                    with Image.open(uploaded_file) as img:

                        if img.width * img.height > 20000000:
                            st.error("Image resolution is too large.")
                            st.stop()

                        st.image(
                            img,
                            use_container_width=True
                        )

                except Exception as e:
                    st.error(f"Invalid image: {e}")
                    st.stop()

            else:
                st.error("Maximum file size is 10 MB.")
                st.stop()

            classify = st.button(
                "♻️ Classify Waste"
            )

        if classify:

            with st.spinner(
                "Analyzing waste image..."
            ):

                try:

                    result = predict_waste(
                        uploaded_file
                    )

                    st.session_state.last_result = result

                    st.session_state.history.append(
                        result
                    )

                except Exception as e:

                    st.session_state.last_result = None

                    st.error(
                        f"Prediction failed: {e}"
                    )

        with right:

            result = st.session_state.last_result

            if classify and result is not None:

                category = result["Category"]

                st.subheader("Classification Result")

                st.success(
                    f"{icons.get(category, '♻️')} "
                    f"{category.upper()}"
                )

                st.metric(
                    "Processing Time",
                    f"{result['Processing Time']} sec"
                )

                st.metric(
                    "Extracted Features",
                    result["Features"]
                )

                st.write(
                    "**Waste Type:**",
                    result["Waste Type"]
                )

                st.write(
                    "**Description:**",
                    result["Description"]
                )

                st.info(
                    "Recommended Bin: "
                    + result["Recommended Bin"]
                )

                st.warning(
                    result["Recommendation"]
                )

            else:

                st.info(
                    "Press Classify Waste to "
                    "generate a prediction."
                )

    st.caption(
        "Predictions may be incorrect. "
        "Always verify the material and local "
        "recycling regulations before disposal."
    )

# ========================================
# MODEL ANALYTICS PAGE
# ========================================

elif page == "📊 Model Analytics":

    st.title("📊 Model Performance Analytics")

    st.subheader("Selected Machine Learning Model")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Model",
        type(model).__name__
    )

    accuracy = model_info.get(
        "validation_accuracy"
    )

    f1 = model_info.get(
        "validation_macro_f1"
    )

    c2.metric(
        "Validation Accuracy",
        f"{accuracy * 100:.2f}%"
        if isinstance(accuracy, (int, float))
        else "Not available"
    )

    c3.metric(
        "Validation Macro F1",
        f"{f1:.4f}"
        if isinstance(f1, (int, float))
        else "Not available"
    )

    st.subheader("Original TrashNet Distribution")

    dataset = pd.DataFrame({
        "Category": [
            "Cardboard",
            "Glass",
            "Metal",
            "Paper",
            "Plastic",
            "Trash"
        ],
        "Images": [
            403, 501, 410,
            594, 482, 137
        ]
    })

    st.bar_chart(
        dataset.set_index("Category")
    )

    st.subheader("Feature Extraction")

    feature_data = pd.DataFrame({
        "Feature": [
            "MobileNetV2 (pretrained)"
        ],
        "Dimensions": [
            1280
        ]
    })

    st.dataframe(
        feature_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Improved Model Test Results")
    a, b, c = st.columns(3)
    a.metric("Test Accuracy", f"{model_info['test_accuracy']:.2%}")
    b.metric("Test Macro F1", f"{model_info['test_macro_f1']:.4f}")
    c.metric("External Accuracy (9 images)", f"{model_info['external_accuracy']:.2%}")
    st.warning("External testing remains weak. This is an academic prototype, not a reliable disposal decision system.")
    evaluation = BASE / "evaluation"

    results_file = (
        evaluation / "final_test_results.csv"
    )

    if results_file.exists():

        st.subheader("Original Baseline: KNN vs SVM Test Results")

        results = pd.read_csv(results_file)

        st.dataframe(
            results,
            use_container_width=True
        )

        if "Model" in results and "Test Accuracy" in results:

            st.bar_chart(
                results.set_index("Model")[
                    "Test Accuracy"
                ]
            )

    experiment_file = (
        evaluation / "controlled_experiments.csv"
    )

    if experiment_file.exists():

        st.subheader("Original Baseline: Controlled Feature Experiments")

        st.dataframe(
            pd.read_csv(experiment_file),
            use_container_width=True
        )

    external_file = (
        evaluation / "external_summary.json"
    )

    if external_file.exists():

        st.subheader("Original Baseline External Image Testing")

        with open(external_file) as f:
            st.json(json.load(f))

    st.subheader("Model Configuration")

    with st.expander("View model information"):

        st.json(model_info)

# ========================================
# PREDICTION HISTORY PAGE
# ========================================

elif page == "📋 Prediction History":

    st.title("📋 Prediction History")

    history = st.session_state.history

    if history:

        df = pd.DataFrame(history)

        c1, c2 = st.columns(2)

        c1.metric(
            "Total Predictions",
            len(df)
        )

        c2.metric(
            "Average Processing Time",
            f"{df['Processing Time'].mean():.4f} sec"
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        st.subheader("Predicted Waste Distribution")

        st.bar_chart(
            df["Category"].value_counts()
        )

        st.download_button(
            "Download Prediction History",
            data=df.to_csv(index=False),
            file_name="EcoSort_History.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()

    else:

        st.info(
            "No predictions yet. "
            "Classify an image first."
        )

    st.caption(
        "History is maintained during the current "
        "website session. Download the CSV to keep it."
    )

# ========================================
# ABOUT PROJECT PAGE
# ========================================

elif page == "ℹ️ About Project":

    st.title("ℹ️ About EcoSort AI")

    st.markdown("""
    ### Project Introduction

    EcoSort AI is a machine learning-based
    waste classification system developed
    to identify waste materials from images.

    ### Dataset

    TrashNet contains 2,527 original images
    across six waste categories.

    ### Machine Learning Algorithms

    - K-Nearest Neighbors (KNN)
    - Support Vector Machine (SVM)

    ### Feature Extraction

    - MobileNetV2 pretrained feature extractor (1280 features)
    - Original baseline: RGB, HOG and LBP

    ### System Architecture

    Image Upload → Preprocessing →
    Feature Extraction → Feature Scaling →
    Trained Model → Waste Category

    ### Technologies

    Python, OpenCV, NumPy, Pandas,
    Scikit-learn, Scikit-image,
    Joblib and Streamlit.

    ### Limitations

    - Only six predefined waste categories.
    - Performance depends on image quality.
    - Complex backgrounds may reduce accuracy.
    - Unknown objects may receive incorrect labels.
    - Designed for single-item image classification.
    - Recycling recommendations are rule-based.

    ### Academic Information

    **University:** Air University

    **Course:** Machine Learning

    **Project:** EcoSort AI

    ### Dataset Source

    https://github.com/garythung/trashnet
    """)

# ----------------------------------------
# FOOTER
# ----------------------------------------

st.divider()

st.caption(
    "EcoSort AI | Machine Learning Project | "
    "Air University"
)
