import torch
from PIL import Image
from torchvision import transforms


# ============================================================
# IMAGE CONFIGURATION
# ============================================================

IMAGE_WIDTH = 250
IMAGE_HEIGHT = 57


# ============================================================
# EXACT TRAINING PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_HEIGHT, IMAGE_WIDTH)
    ),

    transforms.Grayscale(
        num_output_channels=1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    ),
])


# ============================================================
# PREPROCESS IMAGE
# ============================================================

def preprocess_image(image: Image.Image) -> torch.Tensor:

    # Same conversion used during training
    image = image.convert("L")

    image = transform(image)

    # Add batch dimension
    # [1, 57, 250] -> [1, 1, 57, 250]
    image = image.unsqueeze(0)

    return image