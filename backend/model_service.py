from pathlib import Path

import torch

from model.crnn import CRNN
from preprocessing.image_processor import preprocess_image


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "checkpoints"
    / "finetuned_6000_crnn.pth"
)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("=" * 60)
print("LOADING OCR MODEL")
print("=" * 60)

print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT_PATH)


if not CHECKPOINT_PATH.exists():

    raise FileNotFoundError(
        f"Checkpoint not found:\n{CHECKPOINT_PATH}"
    )


checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)


# ============================================================
# LOAD VOCABULARY
# ============================================================

char_to_id = checkpoint["char_to_id"]

id_to_char = checkpoint["id_to_char"]

blank_id = checkpoint["blank_id"]


NUM_CLASSES = len(char_to_id) + 1


print("Vocabulary size:", len(char_to_id))
print("Characters:", "".join(char_to_id.keys()))
print("Blank ID:", blank_id)
print("Number of classes:", NUM_CLASSES)


# ============================================================
# CREATE MODEL
# ============================================================

model = CRNN(
    num_classes=NUM_CLASSES
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)


model.to(DEVICE)

model.eval()


print("Model loaded successfully.")

print("=" * 60)


# ============================================================
# CTC GREEDY DECODER
# ============================================================

def decode_prediction(
    output: torch.Tensor
) -> str:

    # Output:
    # [batch, sequence_length, classes]

    predictions = torch.argmax(
        output,
        dim=2
    )

    # First image in batch
    predictions = predictions[0]

    decoded = []

    previous_id = None

    for token_id in predictions:

        token_id = int(token_id)

        # Remove CTC blank
        if token_id == blank_id:

            previous_id = token_id

            continue

        # Remove consecutive duplicates
        if token_id == previous_id:

            continue

        if token_id in id_to_char:

            decoded.append(
                id_to_char[token_id]
            )

        previous_id = token_id

    return "".join(decoded)


# ============================================================
# PREDICT
# ============================================================

def predict(image) -> str:

    image_tensor = preprocess_image(
        image
    )

    image_tensor = image_tensor.to(
        DEVICE
    )


    with torch.no_grad():

        output = model(
            image_tensor
        )


    prediction = decode_prediction(
        output
    )


    return prediction