
import streamlit as st
import tempfile

from PIL import Image
from src.predict import FacePredictor


st.title("Face Recognition System")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

    if st.button("Recognize Face"):

        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp:

            image.save(temp.name)
            image_path = temp.name

        try:
            predictor = FacePredictor()

            results, output_path = predictor.predict_face(
                image_path
            )

            st.subheader("Recognition Result")
            st.image(output_path)

            for result in results:
                st.write(
                    result["name"],
                    result["confidence"]
                )

        except Exception as e:
            st.error(str(e))
