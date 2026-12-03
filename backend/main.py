from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.model_service import predict


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="CAPTCHA OCR API",
    description="CRNN + CTC CAPTCHA OCR inference API",
    version="1.0.0"
)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "CAPTCHA OCR API is running",
        "status": "ok"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# ============================================================
# PREDICT CAPTCHA
# ============================================================

@app.post("/predict")
async def predict_captcha(
    file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # Validate content type
    # --------------------------------------------------------

    if not file.content_type:

        raise HTTPException(
            status_code=400,
            detail="File type could not be determined."
        )


    allowed_types = {
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp"
    }


    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )


    # --------------------------------------------------------
    # Read uploaded file
    # --------------------------------------------------------

    contents = await file.read()


    if not contents:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )


    # --------------------------------------------------------
    # Open image
    # --------------------------------------------------------

    try:

        image = Image.open(
            BytesIO(contents)
        )

        image.load()

    except UnidentifiedImageError:

        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    try:

        prediction = predict(
            image
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {
        "filename": file.filename,
        "prediction": prediction
    }