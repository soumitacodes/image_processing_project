import streamlit as st
import numpy as np
import joblib
import tempfile
import os

from PIL import Image
from image_processing import extract_features

# ----------------------------------
# 1. Page Configuration
# ----------------------------------

st.set_page_config(
    page_title="Plant Disease Detection", page_icon="🌿", layout="centered"
)


# ----------------------------------
# 2. Load Trained Model
# ----------------------------------

MODEL_PATH = "model/disease_model.pkl"


@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Please run train_model.py first.")

    return joblib.load(MODEL_PATH)


# ----------------------------------
# 3. Disease Recommendations
# ----------------------------------

recommendations = {
    "Healthy": "Your plant appears healthy. Continue regular watering, "
    "proper sunlight and routine monitoring.",
    "Early_Blight": "Possible early blight detected. Remove affected leaves, "
    "avoid wetting foliage and consult an agricultural expert.",
    "Leaf_Spot": "Possible leaf spot detected. Remove severely affected "
    "leaves and seek advice about appropriate treatment.",
}


# ----------------------------------
# 4. Main Application
# ----------------------------------


def main():

    st.title("🌿 Plant Disease Detection System")

    st.write(
        "Upload a plant leaf image to identify possible "
        "diseases using image processing and machine learning."
    )

    st.divider()

    # Load model
    try:
        model = load_model()

    except Exception as e:
        st.error(f"Model loading error: {e}")
        st.info("Train the model first by running: " "python train_model.py")
        return

    # Upload image
    uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

    if uploaded_file is None:
        st.info("Please upload a leaf image to continue.")
        return

    try:

        # Read image
        image = Image.open(uploaded_file).convert("RGB")

        # Display image
        st.subheader("Uploaded Leaf Image")

        st.image(image, caption="Selected Plant Leaf", use_container_width=True)

        st.divider()

        # Predict button
        if st.button("Detect Plant Disease", type="primary", use_container_width=True):

            image_path = None

            try:

                # Save temporary image
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:

                    image.save(temp.name, format="JPEG")
                    image_path = temp.name

                # Extract image features
                with st.spinner("Processing leaf image..."):

                    features = extract_features(image_path)

                    features = features.reshape(1, -1)

                    # Predict disease
                    prediction = model.predict(features)[0]

                    # Prediction confidence
                    probabilities = model.predict_proba(features)[0]

                    confidence = np.max(probabilities) * 100

                # Display result
                st.divider()

                st.subheader("Detection Results")

                if confidence < 60:

                    st.warning(
                        "The prediction confidence is low. "
                        "Please upload a clearer leaf image "
                        "or consult an agricultural expert."
                    )

                else:

                    st.success(
                        f"Predicted Disease: " f"{str(prediction).replace('_', ' ')}"
                    )

                    st.metric(label="Prediction Confidence", value=f"{confidence:.2f}%")

                    # Recommendation
                    st.subheader("Recommended Action")

                    advice = recommendations.get(
                        str(prediction),
                        "No specific recommendation is available "
                        "for this class. Consult an agricultural expert.",
                    )

                    st.info(advice)

                # Show probability for each class
                st.subheader("Class-wise Prediction Scores")

                for class_name, probability in zip(model.classes_, probabilities):

                    st.write(str(class_name).replace("_", " "))

                    st.progress(float(probability))

                    st.caption(f"{probability * 100:.2f}%")

            except Exception as e:

                st.error(f"Image processing or prediction error: {e}")

            finally:

                # Remove temporary image
                if image_path and os.path.exists(image_path):
                    os.remove(image_path)

    except Exception as e:

        st.error(f"Unable to read uploaded image: {e}")

    st.divider()

    st.caption(
        "Note: This application is an educational screening tool. "
        "Its predictions are not a confirmed plant disease diagnosis."
    )


# ----------------------------------
# 5. Run Application
# ----------------------------------

if __name__ == "__main__":
    main()
