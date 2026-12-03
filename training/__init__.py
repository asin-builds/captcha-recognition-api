import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = PROJECT_ROOT / "test_data" / "1-2000.csv"
IMAGE_DIR = PROJECT_ROOT / "test_data" / "images"

CHECKPOINT_PATH = (
    PROJECT_ROOT / "model" / "checkpoints" / "best_crnn.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "model" / "checkpoints" / "finetuned_crnn.pth"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_WIDTH = 250
IMAGE_HEIGHT = 57

BATCH_SIZE = 32

# Lower LR because we are fine-tuning an already trained model
LEARNING_RATE = 0.0001

MAX_EPOCHS = 20

EARLY_STOPPING_PATIENCE = 5

RANDOM_STATE = 42

NUM_WORKERS = 0


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# VOCABULARY
# ============================================================

class Vocabulary:

    def __init__(self, characters):

        self.blank_id = 0

        characters = sorted(set(characters))

        self.char_to_id = {
            char: index + 1
            for index, char in enumerate(characters)
        }

        self.id_to_char = {
            index: char
            for char, index in self.char_to_id.items()
        }

    def encode(self, text):

        return [
            self.char_to_id[char]
            for char in text
        ]

    def __len__(self):

        return len(self.char_to_id) + 1


# ============================================================
# DATASET
# ============================================================

class CaptchaDataset(Dataset):

    def __init__(
        self,
        dataframe,
        image_dir,
        vocabulary,
        transform
    ):

        self.dataframe = dataframe.reset_index(drop=True)

        self.image_dir = image_dir

        self.vocabulary = vocabulary

        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        filename = str(row["filename"]).strip()

        label = str(row["label"]).strip().upper()

        image_path = self.image_dir / filename

        image = Image.open(image_path).convert("L")

        image = self.transform(image)

        target = torch.tensor(
            self.vocabulary.encode(label),
            dtype=torch.long
        )

        return image, target


# ============================================================
# COLLATE FUNCTION
# ============================================================

def collate_fn(batch):

    images = []
    targets = []
    target_lengths = []

    for image, target in batch:

        images.append(image)

        targets.append(target)

        target_lengths.append(len(target))

    images = torch.stack(images)

    targets = torch.cat(targets)

    target_lengths = torch.tensor(
        target_lengths,
        dtype=torch.long
    )

    return images, targets, target_lengths


# ============================================================
# TRANSFORMS
# ============================================================

# Training:
# Moderate augmentation only.
#
# We intentionally do NOT use aggressive transformations because
# this is already a small, well-performing OCR dataset.

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_HEIGHT, IMAGE_WIDTH)
    ),

    transforms.RandomAffine(
        degrees=2,
        translate=(0.02, 0.02),
        scale=(0.98, 1.02),
        shear=2
    ),

    transforms.GaussianBlur(
        kernel_size=3,
        sigma=(0.1, 0.5)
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


# Validation:
# NO augmentation.

val_transform = transforms.Compose([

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
# LOAD DATA
# ============================================================

def load_data():

    dataframe = pd.read_csv(CSV_PATH)

    if "filename" not in dataframe.columns:
        raise ValueError(
            "CSV must contain a 'filename' column."
        )

    if "label" not in dataframe.columns:
        raise ValueError(
            "CSV must contain a 'label' column."
        )

    dataframe["filename"] = (
        dataframe["filename"]
        .astype(str)
        .str.strip()
    )

    dataframe["label"] = (
        dataframe["label"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Reproduce the EXACT split used during original training.
    train_df, temp_df = train_test_split(
        dataframe,
        test_size=400,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    val_df, _ = train_test_split(
        temp_df,
        test_size=200,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    return train_df, val_df


# ============================================================
# BUILD VOCABULARY
# ============================================================

def build_vocabulary(train_df):

    characters = set()

    for label in train_df["label"]:

        characters.update(label)

    vocabulary = Vocabulary(characters)

    return vocabulary


# ============================================================
# MODEL
# ============================================================

def load_model(vocabulary):

    # Import your EXACT existing CRNN architecture.
    from model.crnn import CRNN

    model = CRNN(
        num_classes=len(vocabulary)
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)

    return model


# ============================================================
# CTC LOSS
# ============================================================

criterion = nn.CTCLoss(
    blank=0,
    zero_infinity=True
)


# ============================================================
# CTC DECODE
# ============================================================

def decode_prediction(
    output,
    vocabulary
):

    predictions = output.argmax(
        dim=2
    )

    predictions = predictions[0].tolist()

    decoded = []

    previous = None

    for token in predictions:

        if token == vocabulary.blank_id:

            previous = token

            continue

        if token == previous:

            continue

        if token in vocabulary.id_to_char:

            decoded.append(
                vocabulary.id_to_char[token]
            )

        previous = token

    return "".join(decoded)


# ============================================================
# VALIDATION
# ============================================================

def validate(
    model,
    dataloader,
    vocabulary
):

    model.eval()

    total_loss = 0.0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, targets, target_lengths in dataloader:

            images = images.to(DEVICE)

            targets = targets.to(DEVICE)

            target_lengths = target_lengths.to(DEVICE)

            outputs = model(images)

            # CRNN output:
            # [batch, time, classes]

            log_probs = outputs.log_softmax(
                dim=2
            )

            log_probs = log_probs.permute(
                1, 0, 2
            )

            batch_size = images.size(0)

            input_lengths = torch.full(
                size=(batch_size,),
                fill_value=outputs.size(1),
                dtype=torch.long,
                device=DEVICE
            )

            loss = criterion(
                log_probs,
                targets,
                input_lengths,
                target_lengths
            )

            total_loss += loss.item()

            # Exact-match validation accuracy
            for i in range(batch_size):

                prediction = decode_prediction(
                    outputs[i:i + 1],
                    vocabulary
                )

                start = sum(
                    target_lengths[:i]
                ).item()

                end = start + target_lengths[i].item()

                actual_ids = targets[
                    start:end
                ].tolist()

                actual = "".join(
                    vocabulary.id_to_char[token]
                    for token in actual_ids
                )

                if prediction == actual:

                    correct += 1

                total += 1

    average_loss = (
        total_loss / len(dataloader)
    )

    accuracy = (
        correct / total
    ) * 100

    return average_loss, accuracy


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(RANDOM_STATE)

    print("=" * 70)
    print("CRNN + CTC FINE-TUNING")
    print("=" * 70)

    print(f"Device              : {DEVICE}")
    print(f"CSV                 : {CSV_PATH}")
    print(f"Image directory     : {IMAGE_DIR}")
    print(f"Starting checkpoint : {CHECKPOINT_PATH}")
    print(f"Output checkpoint   : {OUTPUT_PATH}")
    print(f"Learning rate       : {LEARNING_RATE}")
    print(f"Batch size          : {BATCH_SIZE}")
    print(f"Max epochs          : {MAX_EPOCHS}")
    print()

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    train_df, val_df = load_data()

    print("DATASET")
    print("-" * 70)

    print(f"Training samples   : {len(train_df)}")
    print(f"Validation samples : {len(val_df)}")

    # --------------------------------------------------------
    # Vocabulary
    # --------------------------------------------------------

    vocabulary = build_vocabulary(
        train_df
    )

    print()
    print("VOCABULARY")
    print("-" * 70)

    print(
        f"Characters : "
        f"{''.join(sorted(vocabulary.char_to_id.keys()))}"
    )

    print(
        f"Vocabulary size : "
        f"{len(vocabulary.char_to_id)}"
    )

    print(
        f"CTC classes     : "
        f"{len(vocabulary)}"
    )

    print(
        f"Blank ID        : "
        f"{vocabulary.blank_id}"
    )

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_dataset = CaptchaDataset(
        train_df,
        IMAGE_DIR,
        vocabulary,
        train_transform
    )

    val_dataset = CaptchaDataset(
        val_df,
        IMAGE_DIR,
        vocabulary,
        val_transform
    )

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    # --------------------------------------------------------
    # Load pretrained model
    # --------------------------------------------------------

    print()
    print("LOADING PRETRAINED MODEL")
    print("-" * 70)

    model = load_model(
        vocabulary
    )

    print("Pretrained model loaded successfully.")

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # --------------------------------------------------------
    # Fine-tuning
    # --------------------------------------------------------

    best_val_accuracy = 0.0

    best_val_loss = float("inf")

    epochs_without_improvement = 0

    print()
    print("=" * 70)
    print("STARTING FINE-TUNING")
    print("=" * 70)

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for images, targets, target_lengths in train_loader:

            images = images.to(DEVICE)

            targets = targets.to(DEVICE)

            target_lengths = target_lengths.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            log_probs = outputs.log_softmax(
                dim=2
            )

            log_probs = log_probs.permute(
                1, 0, 2
            )

            batch_size = images.size(0)

            input_lengths = torch.full(
                size=(batch_size,),
                fill_value=outputs.size(1),
                dtype=torch.long,
                device=DEVICE
            )

            loss = criterion(
                log_probs,
                targets,
                input_lengths,
                target_lengths
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            running_loss += loss.item()

        train_loss = (
            running_loss /
            len(train_loader)
        )

        # Validation
        val_loss, val_accuracy = validate(
            model,
            val_loader,
            vocabulary
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Exact: {val_accuracy:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if (
            val_accuracy > best_val_accuracy
            or (
                val_accuracy == best_val_accuracy
                and val_loss < best_val_loss
            )
        ):

            best_val_accuracy = val_accuracy

            best_val_loss = val_loss

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "char_to_id":
                        vocabulary.char_to_id,

                    "id_to_char":
                        vocabulary.id_to_char,

                    "blank_id":
                        vocabulary.blank_id,

                    "val_accuracy":
                        best_val_accuracy,

                    "val_loss":
                        best_val_loss
                },
                OUTPUT_PATH
            )

            print(
                f"  ✓ Best model saved "
                f"({best_val_accuracy:.2f}%)"
            )

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print()
            print(
                "Early stopping triggered."
            )

            break

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINE-TUNING COMPLETE")
    print("=" * 70)

    print(
        f"Best validation exact accuracy : "
        f"{best_val_accuracy:.2f}%"
    )

    print(
        f"Best validation loss           : "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Saved checkpoint               : "
        f"{OUTPUT_PATH}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()