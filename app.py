import streamlit as st
from PIL import Image
from predict import load_model, predict_image

# Page configuration
st.set_page_config(
    page_title="Car Damage Analyzer",
    page_icon="🚗",
    layout="centered"
)

st.title("🚗 Car Damage Analyzer")
st.write("Upload a car image to detect its damage severity.")

# Load model
@st.cache_resource
def get_model():
    return load_model()

model = get_model()

# Upload image
uploaded_file = st.file_uploader(
    "Upload a car image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Car Image", use_container_width=True)

    if st.button("Analyze Damage"):

        with st.spinner("Analyzing car damage..."):

            result = predict_image(image, model)

        st.success("Analysis Complete!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Damage Category", result["damage"])

        with col2:
            st.metric("Confidence", f'{result["confidence"]:.2f}%')

        # Severity Index
        st.subheader("Severity Index")
        st.progress(min(max(int(result["severity"]), 0), 100))
        st.write(f'{result["severity"]:.2f} / 100')

        # Repair Cost
        st.subheader("Estimated Repair Cost")
        st.metric("Approximate Cost", result["repair_cost"])

        st.caption(
            "Illustrative category-based estimate. "
            "Actual repair costs may vary after professional inspection."
        )