import requests
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CAPTCHA OCR",
    page_icon="🔎",
    layout="centered"
)


# ============================================================
# TITLE
# ============================================================

st.title("🔎 CAPTCHA OCR")

st.write(
    "Upload a CAPTCHA image and let the CRNN model predict the text."
)


# ============================================================
# API CONFIGURATION
# ============================================================

API_URL = "http://127.0.0.1:8000/predict"


# ============================================================
# IMAGE UPLOADER
# ============================================================

uploaded_file = st.file_uploader(
    "Upload CAPTCHA image",
    type=[
        "png",
        "jpg",
        "jpeg",
        "webp"
    ]
)


# ============================================================
# DISPLAY IMAGE
# ============================================================

if uploaded_file is not None:

    st.image(
        uploaded_file,
        caption="Uploaded CAPTCHA",
        width=400
    )


    # --------------------------------------------------------
    # PREDICT BUTTON
    # --------------------------------------------------------

    if st.button(
        "Predict CAPTCHA",
        type="primary"
    ):

        with st.spinner(
            "Predicting..."
        ):

            try:

                uploaded_file.seek(0)

                response = requests.post(
                    API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file,
                            uploaded_file.type
                        )
                    },
                    timeout=30
                )


                # ------------------------------------------------
                # Successful response
                # ------------------------------------------------

                if response.status_code == 200:

                    result = response.json()

                    prediction = result[
                        "prediction"
                    ]


                    st.success(
                        "Prediction completed!"
                    )


                    st.subheader(
                        "Predicted CAPTCHA"
                    )


                    st.code(
                        prediction,
                        language=None
                    )


                # ------------------------------------------------
                # API error
                # ------------------------------------------------

                else:

                    try:

                        error = response.json()

                        message = error.get(
                            "detail",
                            "Unknown API error"
                        )

                    except Exception:

                        message = response.text


                    st.error(
                        f"API Error: {message}"
                    )


            except requests.exceptions.ConnectionError:

                st.error(
                    "Could not connect to the FastAPI server."
                )

                st.info(
                    "Make sure FastAPI is running."
                )


            except requests.exceptions.Timeout:

                st.error(
                    "Prediction request timed out."
                )


            except Exception as error:

                st.error(
                    f"Unexpected error: {error}"
                )