
import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image

# Load trained model
model = joblib.load("models/vision_model.pkl")

# Load eye detector
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# Page settings
st.set_page_config(
    page_title="VISION | Eye Recognition",
    page_icon="👁️",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f7f8fc;
}
.title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #26345c;
}
.subtitle {
    text-align: center;
    color: #68738a;
    font-size: 17px;
}
.result {
    padding: 22px;
    border-radius: 14px;
    background: #eef3ff;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="title">👁️ VISION</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="subtitle">AI-Powered Eye Gesture Recognition</div>',
    unsafe_allow_html=True
)

st.write("")
st.write(
    "Upload an eye image to detect the eye region "
    "and classify its state using machine learning."
)

st.divider()

# Upload section
st.subheader("Upload Eye Image")

# Initialize session state BEFORE using it
if "reset_counter" not in st.session_state:
    st.session_state["reset_counter"] = 0


# Image uploader
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(
        image,
        caption="Uploaded Image",
        width=350
    )

    if st.button(
        "Predict Eye State",
        type="primary",
        key="predict_eye_button",
        use_container_width=True
    ):

        img = np.array(image)

        # Detect eye region
        detected_eyes = eye_cascade.detectMultiScale(
            img,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20)
        )

        if len(detected_eyes) == 0:

            st.error(
                "No eye detected. Please upload a clearer image."
            )

        else:

            # Select largest detected eye
            x, y, w, h = max(
                detected_eyes,
                key=lambda box: box[2] * box[3]
            )

            eye_crop = img[y:y+h, x:x+w]

            # Preprocessing
            eye_crop = cv2.resize(eye_crop, (64, 64))

            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8)
            )

            eye_crop = clahe.apply(eye_crop)

            eye_crop = (
                eye_crop.astype("float32") / 255.0
            ).flatten().reshape(1, -1)

            # Prediction
            prediction = model.predict(eye_crop)[0]

            probabilities = model.predict_proba(eye_crop)[0]
            confidence = np.max(probabilities) * 100

            st.divider()
            st.subheader("Analysis Result")

            if prediction == 1:
                st.success("👁️ Open Eyes Detected")
            else:
                st.warning("😴 Closed Eyes Detected")

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.caption(
                "Powered by the VISION Random Forest model "
                "with CLAHE preprocessing."
            )

st.divider()

st.markdown(
    "<center>VISION | Eye Gesture Recognition Project</center>",
    unsafe_allow_html=True
)
