import sys
from pathlib import Path

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

import random

import numpy as np
import pandas as pd

from PIL import Image

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from torchvision import transforms

from sklearn.model_selection import train_test_split


# ============================================================
# CAPTCHA SPECIFICATION
# ============================================================

CAPTCHA_LENGTH = 5

IMAGE_WIDTH = 250
IMAGE_HEIGHT = 57

EXPECTED_NATIVE_WIDTH = 200
EXPECTED_NATIVE_HEIGHT = 50

CHARACTERS = "2345678ABCDEFGHKMNPRWXY"

BLANK_ID = 0


# ============================================================
# DATA CONFIGURATION
# ============================================================

CSV_PATH = (
    PROJECT_ROOT
    / "test_data"
    / "label.csv"
)

IMAGE_DIR = (
    PROJECT_ROOT
    / "test_data"
    / "images"
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

STARTING_CHECKPOINT = (
    PROJECT_ROOT
    / "model"
    / "checkpoints"
    / "best_crnn.pth"
)

OUTPUT_CHECKPOINT = (
    PROJECT_ROOT
    / "model"
    / "checkpoints"
    / "finetuned_6000_crnn.pth"
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 32

LEARNING_RATE = 0.0001

MAX_EPOCHS = 30

EARLY_STOPPING_PATIENCE = 6

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0

SEED = 42


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

VALIDATION_SIZE = 0.10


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

        self.blank_id = BLANK_ID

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

    def decode(self, indices):

        decoded = []

        previous_id = None

        for token_id in indices:

            token_id = int(token_id)

            # CTC blank
            if token_id == self.blank_id:

                previous_id = token_id

                continue

            # CTC repeated token
            if token_id == previous_id:

                continue

            if token_id in self.id_to_char:

                decoded.append(
                    self.id_to_char[token_id]
                )

            previous_id = token_id

        return "".join(decoded)

    def __len__(self):

        return len(self.char_to_id)


# ============================================================
# TRANSFORMS
# ============================================================

# IMPORTANT:
# We use only mild augmentation.
#
# The CAPTCHA already contains:
# - fish-eye distortion
# - grid lines
# - thick interference lines
#
# Therefore we do not want aggressive transformations
# that destroy the real CAPTCHA structure.

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_HEIGHT, IMAGE_WIDTH)
    ),

    transforms.RandomAffine(
        degrees=2,
        translate=(0.015, 0.015),
        scale=(0.99, 1.01),
        shear=1
    ),

    transforms.Grayscale(
        num_output_channels=1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])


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
    )
])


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

        self.dataframe = dataframe.reset_index(
            drop=True
        )

        self.image_dir = Path(
            image_dir
        )

        self.vocabulary = vocabulary

        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        filename = str(
            row["filename"]
        ).strip()

        label = str(
            row["label"]
        ).strip()

        image_path = (
            self.image_dir
            / filename
        )

        image = Image.open(
            image_path
        )

        image = image.convert("L")

        image = self.transform(
            image
        )

        target = torch.tensor(
            self.vocabulary.encode(label),
            dtype=torch.long
        )

        return (
            image,
            target,
            label
        )


# ============================================================
# COLLATE FUNCTION
# ============================================================

def collate_fn(batch):

    images = []

    targets = []

    labels = []

    for image, target, label in batch:

        images.append(image)

        targets.append(target)

        labels.append(label)

    images = torch.stack(
        images
    )

    target_lengths = torch.tensor(
        [
            len(target)
            for target in targets
        ],
        dtype=torch.long
    )

    targets = torch.cat(
        targets
    )

    return (
        images,
        targets,
        target_lengths,
        labels
    )


# ============================================================
# LOAD CSV
# ============================================================

def load_dataframe():

    if not CSV_PATH.exists():

        raise FileNotFoundError(
            f"\nCSV not found:\n{CSV_PATH}"
        )

    dataframe = pd.read_csv(
        CSV_PATH
    )

    required_columns = {
        "filename",
        "label"
    }

    if not required_columns.issubset(
        dataframe.columns
    ):

        raise ValueError(
            "CSV must contain exactly the "
            "'filename' and 'label' columns."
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
    )

    dataframe = dataframe[
        (dataframe["filename"] != "")
        &
        (dataframe["label"] != "")
    ].copy()

    return dataframe


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset(dataframe):

    print()

    print("=" * 70)

    print("VALIDATING 6,000 IMAGE DATASET")

    print("=" * 70)

    # --------------------------------------------------------
    # Number of rows
    # --------------------------------------------------------

    print(
        f"CSV rows           : {len(dataframe)}"
    )

    if len(dataframe) != 6000:

        raise ValueError(
            f"Expected 6000 labeled samples, "
            f"but found {len(dataframe)}."
        )

    # --------------------------------------------------------
    # Label length
    # --------------------------------------------------------

    invalid_length = dataframe[
        dataframe["label"].str.len()
        != CAPTCHA_LENGTH
    ]

    print(
        f"Labels with 5 chars: "
        f"{len(dataframe) - len(invalid_length)}"
    )

    if len(invalid_length) > 0:

        print(
            "\nInvalid label examples:"
        )

        print(
            invalid_length.head(10)
        )

        raise ValueError(
            "Some labels are not exactly "
            "5 characters long."
        )

    # --------------------------------------------------------
    # Vocabulary
    # --------------------------------------------------------

    found_characters = sorted(
        set(
            "".join(
                dataframe["label"].tolist()
            )
        )
    )

    expected_characters = sorted(
        CHARACTERS
    )

    print(
        f"Characters found  : "
        f"{''.join(found_characters)}"
    )

    print(
        f"Expected characters: "
        f"{''.join(expected_characters)}"
    )

    unexpected = (
        set(found_characters)
        - set(expected_characters)
    )

    if unexpected:

        raise ValueError(
            "Unexpected characters found: "
            f"{sorted(unexpected)}"
        )

    missing = (
        set(expected_characters)
        - set(found_characters)
    )

    if missing:

        print(
            f"Characters not present in this dataset: "
            f"{sorted(missing)}"
        )

    # --------------------------------------------------------
    # Image files
    # --------------------------------------------------------

    print()

    print(
        "Checking image files..."
    )

    missing_images = []

    for filename in dataframe["filename"]:

        image_path = (
            IMAGE_DIR
            / filename
        )

        if not image_path.exists():

            missing_images.append(
                filename
            )

    print(
        f"Missing images    : "
        f"{len(missing_images)}"
    )

    if missing_images:

        print(
            "\nMissing image examples:"
        )

        for filename in missing_images[:10]:

            print(
                f"  {filename}"
            )

        raise FileNotFoundError(
            "Some images referenced by the "
            "CSV are missing."
        )

    print()

    print(
        "Dataset validation successful."
    )


# ============================================================
# BUILD VOCABULARY
# ============================================================

def build_vocabulary(dataframe):

    all_characters = set()

    for label in dataframe["label"]:

        all_characters.update(
            label
        )

    vocabulary = Vocabulary(
        all_characters
    )

    return vocabulary


# ============================================================
# LOAD PRETRAINED MODEL
# ============================================================

def load_model(
    vocabulary,
    device
):

    from model.crnn import CRNN

    num_classes = (
        len(vocabulary)
        + 1
    )

    model = CRNN(
        num_classes=num_classes
    )

    checkpoint = torch.load(
        STARTING_CHECKPOINT,
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and
        "model_state_dict" in checkpoint
    ):

        state_dict = (
            checkpoint[
                "model_state_dict"
            ]
        )

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.to(device)

    return model


# ============================================================
# CTC LOSS
# ============================================================

def create_ctc_loss():

    return nn.CTCLoss(
        blank=BLANK_ID,
        zero_infinity=True
    )


# ============================================================
# DECODE
# ============================================================

def decode_predictions(
    outputs,
    vocabulary
):

    predicted_ids = torch.argmax(
        outputs,
        dim=2
    )

    predictions = []

    for sequence in predicted_ids:

        prediction = (
            vocabulary.decode(
                sequence
            )
        )

        predictions.append(
            prediction
        )

    return predictions


# ============================================================
# CHARACTER ACCURACY
# ============================================================

def calculate_character_accuracy(
    predictions,
    labels
):

    correct = 0

    total = 0

    for prediction, label in zip(
        predictions,
        labels
    ):

        # CAPTCHA is expected to have
        # exactly 5 characters.

        for index in range(
            CAPTCHA_LENGTH
        ):

            total += 1

            if (
                index < len(prediction)
                and
                index < len(label)
                and
                prediction[index]
                == label[index]
            ):

                correct += 1

    if total == 0:

        return 0.0

    return (
        correct / total
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device
):

    model.train()

    running_loss = 0.0

    total_batches = 0
  
    for (
        images,
        targets,
        target_lengths,
        labels
    ) in dataloader:

        images = images.to(
            device
        )

        targets = targets.to(
            device
        )

        target_lengths = (
            target_lengths.to(
                device
            )
        )

        optimizer.zero_grad()

        outputs = model(
            images
        )

        # [batch, time, classes]
        log_probs = (
            outputs.log_softmax(
                dim=2
            )
        )

        # CTC expects:
        # [time, batch, classes]

        log_probs = (
            log_probs.permute(
                1,
                0,
                2
            )
        )

        input_lengths = torch.full(
            size=(
                images.size(0),
            ),
            fill_value=outputs.size(1),
            dtype=torch.long,
            device=device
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

        running_loss += (
            loss.item()
        )

        total_batches += 1

    if total_batches == 0:

        return 0.0

    return (
        running_loss
        /
        total_batches
    )


# ============================================================
# VALIDATION
# ============================================================

def validate(
    model,
    dataloader,
    criterion,
    device,
    vocabulary
):

    model.eval()

    running_loss = 0.0

    total_batches = 0

    exact_correct = 0

    total_samples = 0

    all_predictions = []

    all_labels = []

    with torch.no_grad():

        for (
            images,
            targets,
            target_lengths,
            labels
        ) in dataloader:

            images = images.to(
                device
            )

            targets = targets.to(
                device
            )

            target_lengths = (
                target_lengths.to(
                    device
                )
            )

            outputs = model(
                images
            )

            log_probs = (
                outputs.log_softmax(
                    dim=2
                )
            )

            log_probs = (
                log_probs.permute(
                    1,
                    0,
                    2
                )
            )

            input_lengths = torch.full(
                size=(
                    images.size(0),
                ),
                fill_value=outputs.size(1),
                dtype=torch.long,
                device=device
            )

            loss = criterion(
                log_probs,
                targets,
                input_lengths,
                target_lengths
            )

            running_loss += (
                loss.item()
            )

            total_batches += 1

            predictions = (
                decode_predictions(
                    outputs,
                    vocabulary
                )
            )

            for prediction, label in zip(
                predictions,
                labels
            ):

                if prediction == label:

                    exact_correct += 1

                total_samples += 1

                all_predictions.append(
                    prediction
                )

                all_labels.append(
                    label
                )

    if total_batches > 0:

        val_loss = (
            running_loss
            /
            total_batches
        )

    else:

        val_loss = 0.0

    if total_samples > 0:

        exact_accuracy = (
            exact_correct
            /
            total_samples
        )

    else:

        exact_accuracy = 0.0

    character_accuracy = (
        calculate_character_accuracy(
            all_predictions,
            all_labels
        )
    )

    return (
        val_loss,
        exact_accuracy,
        character_accuracy
    )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    vocabulary,
    epoch,
    val_loss,
    val_accuracy,
    character_accuracy
):

    checkpoint = {

        "model_state_dict":
            model.state_dict(),

        "epoch":
            epoch,

        "val_loss":
            val_loss,

        "val_accuracy":
            val_accuracy,

        "character_accuracy":
            character_accuracy,

        "char_to_id":
            vocabulary.char_to_id,

        "id_to_char":
            vocabulary.id_to_char,

        "blank_id":
            vocabulary.blank_id,

        "num_classes":
            len(vocabulary) + 1,

        "image_width":
            IMAGE_WIDTH,

        "image_height":
            IMAGE_HEIGHT,

        "captcha_length":
            CAPTCHA_LENGTH,

        "characters":
            CHARACTERS,

        "training_samples":
            6000
    }

    torch.save(
        checkpoint,
        OUTPUT_CHECKPOINT
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(
        SEED
    )

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)

    print(
        "CRNN + CTC 6,000-SAMPLE FINE-TUNING"
    )

    print("=" * 70)

    print(
        f"Device              : {device}"
    )

    print(
        f"CSV                 : {CSV_PATH}"
    )

    print(
        f"Image directory     : {IMAGE_DIR}"
    )

    print(
        f"Starting checkpoint : "
        f"{STARTING_CHECKPOINT}"
    )

    print(
        f"Output checkpoint   : "
        f"{OUTPUT_CHECKPOINT}"
    )

    print(
        f"Learning rate       : "
        f"{LEARNING_RATE}"
    )

    print(
        f"Batch size          : "
        f"{BATCH_SIZE}"
    )

    print(
        f"Max epochs          : "
        f"{MAX_EPOCHS}"
    )

    # --------------------------------------------------------
    # FILE CHECKS
    # --------------------------------------------------------

    if not CSV_PATH.exists():

        raise FileNotFoundError(
            f"\nCSV not found:\n{CSV_PATH}"
        )

    if not IMAGE_DIR.exists():

        raise FileNotFoundError(
            f"\nImage directory not found:\n"
            f"{IMAGE_DIR}"
        )

    if not STARTING_CHECKPOINT.exists():

        raise FileNotFoundError(
            "\nStarting checkpoint not found:\n"
            f"{STARTING_CHECKPOINT}"
        )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    dataframe = load_dataframe()

    validate_dataset(
        dataframe
    )

    # --------------------------------------------------------
    # TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------

    train_df, val_df = train_test_split(
        dataframe,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        shuffle=True
    )

    print()

    print("=" * 70)

    print("TRAIN / VALIDATION SPLIT")

    print("=" * 70)

    print(
        f"Training samples   : "
        f"{len(train_df)}"
    )

    print(
        f"Validation samples : "
        f"{len(val_df)}"
    )

    print(
        f"Total               : "
        f"{len(train_df) + len(val_df)}"
    )

    # --------------------------------------------------------
    # VOCABULARY
    # --------------------------------------------------------

    vocabulary = build_vocabulary(
        train_df
    )

    print()

    print("=" * 70)

    print("VOCABULARY")

    print("=" * 70)

    print(
        f"Characters : "
        f"{''.join(sorted(vocabulary.char_to_id.keys()))}"
    )

    print(
        f"Vocabulary size : "
        f"{len(vocabulary)}"
    )

    print(
        f"CTC classes     : "
        f"{len(vocabulary) + 1}"
    )

    print(
        f"Blank ID        : "
        f"{vocabulary.blank_id}"
    )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = CaptchaDataset(
        dataframe=train_df,
        image_dir=IMAGE_DIR,
        vocabulary=vocabulary,
        transform=train_transform
    )

    val_dataset = CaptchaDataset(
        dataframe=val_df,
        image_dir=IMAGE_DIR,
        vocabulary=vocabulary,
        transform=val_transform
    )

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
    # MODEL
    # --------------------------------------------------------

    print()

    print("=" * 70)

    print("LOADING PRETRAINED MODEL")

    print("=" * 70)

    model = load_model(
        vocabulary,
        device
    )

    print(
        "Pretrained model loaded successfully."
    )

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = create_ctc_loss()

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2
        )
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print()

    print("=" * 70)

    print(
        "STARTING 6,000-SAMPLE FINE-TUNING"
    )

    print("=" * 70)

    best_val_accuracy = -1.0

    best_val_loss = float(
        "inf"
    )

    epochs_without_improvement = 0

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device
        )

        (
            val_loss,
            val_accuracy,
            character_accuracy
        ) = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            vocabulary=vocabulary
        )

        scheduler.step(
            val_loss
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        print()

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS}"
        )

        print(
            f"Train Loss          : "
            f"{train_loss:.4f}"
        )

        print(
            f"Validation Loss     : "
            f"{val_loss:.4f}"
        )

        print(
            f"Exact Accuracy      : "
            f"{val_accuracy * 100:.2f}%"
        )

        print(
            f"Character Accuracy  : "
            f"{character_accuracy * 100:.2f}%"
        )

        print(
            f"Learning Rate       : "
            f"{current_lr:.7f}"
        )

        # ----------------------------------------------------
        # BEST MODEL
        # ----------------------------------------------------

        improved = False

        if val_accuracy > best_val_accuracy:

            improved = True

        elif (
            val_accuracy == best_val_accuracy
            and
            val_loss < best_val_loss
        ):

            improved = True

        if improved:

            best_val_accuracy = (
                val_accuracy
            )

            best_val_loss = (
                val_loss
            )

            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                vocabulary=vocabulary,
                epoch=epoch,
                val_loss=val_loss,
                val_accuracy=val_accuracy,
                character_accuracy=character_accuracy
            )

            print(
                "✓ Best model saved."
            )

        else:

            epochs_without_improvement += 1

            print(
                f"No improvement for "
                f"{epochs_without_improvement} "
                f"epoch(s)."
            )

        # ----------------------------------------------------
        # EARLY STOPPING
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
    # FINAL SUMMARY
    # --------------------------------------------------------

    print()

    print("=" * 70)

    print(
        "6,000-SAMPLE FINE-TUNING COMPLETE"
    )

    print("=" * 70)

    print(
        f"Best validation exact accuracy : "
        f"{best_val_accuracy * 100:.2f}%"
    )

    print(
        f"Best validation loss            : "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Saved checkpoint                : "
        f"{OUTPUT_CHECKPOINT}"
    )

    print()

    print(
        "CAPTCHA specification:"
    )

    print(
        f"  Length              : "
        f"{CAPTCHA_LENGTH} characters"
    )

    print(
        f"  Approx. native size: "
        f"{EXPECTED_NATIVE_WIDTH}x"
        f"{EXPECTED_NATIVE_HEIGHT}"
    )

    print(
        f"  Model input size   : "
        f"{IMAGE_WIDTH}x{IMAGE_HEIGHT}"
    )

    print(
        f"  Characters         : "
        f"{CHARACTERS}"
    )

    print(
        "  Distortion         : fish-eye / curved"
    )

    print(
        "  Interference       : grid + thick line"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "The 2001-3000 test set was NOT used "
        "for training or validation."
    )

    print()

    print(
        "Next step:"
    )

    print(
        "Evaluate finetuned_6000_crnn.pth "
        "on the untouched 2001-3000 test set."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()