import csv
import time
import math
from pathlib import Path

import torch
from PIL import Image

from model.crnn import CRNN
from preprocessing.image_processor import preprocess_image
from evaluation.metrics import evaluate_predictions


# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = BASE_DIR / "model" / "checkpoints" / "finetuned_6000_crnn.pth"

TEST_DIR = Path.home() / "Desktop" / "captcha_crnn" / "test_data"
IMAGE_DIR = TEST_DIR / "images"
LABEL_FILE = TEST_DIR / "labels.csv"

RESULT_DIR = BASE_DIR / "evaluation" / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)
print("Checkpoint:", CHECKPOINT_PATH)


# Load model
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

char_to_id = checkpoint["char_to_id"]
id_to_char = checkpoint["id_to_char"]
blank_id = checkpoint["blank_id"]

model = CRNN(num_classes=len(char_to_id) + 1)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()


# CTC decoder
def decode_prediction(output):

    predictions = torch.argmax(output, dim=2)[0]

    result = []
    previous_id = None

    for token in predictions:

        token_id = token.item()

        if token_id != blank_id and token_id != previous_id:
            if token_id in id_to_char:
                result.append(id_to_char[token_id])

        previous_id = token_id

    return "".join(result)


# Load test labels
with open(LABEL_FILE, "r", newline="") as file:
    reader = csv.DictReader(file)
    test_data = list(reader)


predictions = []
actual_labels = []
latencies = []
prediction_details = []

total_start = time.perf_counter()


# Evaluate images
for row in test_data:

    image_path = IMAGE_DIR / row["filename"]
    actual = row["label"].strip()

    if not image_path.exists():
        print("Missing image:", row["filename"])
        continue

    start_time = time.perf_counter()

    with Image.open(image_path) as image:
        image_tensor = preprocess_image(image).to(device)

    with torch.no_grad():
        output = model(image_tensor)

    prediction = decode_prediction(output)

    if device.type == "cuda":
        torch.cuda.synchronize()

    latency = (time.perf_counter() - start_time) * 1000

    predictions.append(prediction)
    actual_labels.append(actual)
    latencies.append(latency)

    prediction_details.append({
        "filename": row["filename"],
        "actual": actual,
        "predicted": prediction,
        "correct": prediction == actual,
        "latency_ms": round(latency, 3)
    })


total_time = time.perf_counter() - total_start


# Calculate accuracy
metrics = evaluate_predictions(predictions, actual_labels)


# Calculate performance
latencies_sorted = sorted(latencies)

average_latency = sum(latencies) / len(latencies)

median_latency = latencies_sorted[len(latencies_sorted) // 2]

p95_index = math.ceil(0.95 * len(latencies_sorted)) - 1
p95_latency = latencies_sorted[p95_index]

throughput = len(latencies) / total_time


# Print report
print("\n" + "=" * 50)
print("CAPTCHA MODEL EVALUATION REPORT")
print("=" * 50)

print("\nACCURACY")
print("-" * 30)
print(f"Total samples         : {metrics['total_samples']}")
print(f"Correct predictions   : {metrics['correct_predictions']}")
print(f"Incorrect predictions : {metrics['incorrect_predictions']}")
print(f"Exact-match accuracy  : {metrics['exact_match_accuracy']:.2f}%")
print(f"Character accuracy    : {metrics['character_accuracy']:.2f}%")

print("\nPERFORMANCE")
print("-" * 30)
print(f"Average latency       : {average_latency:.3f} ms")
print(f"Median latency        : {median_latency:.3f} ms")
print(f"P95 latency           : {p95_latency:.3f} ms")
print(f"Throughput            : {throughput:.2f} CAPTCHAs/sec")
print(f"Total evaluation time : {total_time:.2f} seconds")

print("=" * 50)


# Save prediction details
with open(RESULT_DIR / "prediction_details.csv", "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "actual",
            "predicted",
            "correct",
            "latency_ms"
        ]
    )

    writer.writeheader()
    writer.writerows(prediction_details)


# Save overall evaluation results
with open(RESULT_DIR / "evaluation_results.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Metric", "Value"])

    for name, value in metrics.items():
        writer.writerow([name, value])

    writer.writerow(["average_latency_ms", average_latency])
    writer.writerow(["median_latency_ms", median_latency])
    writer.writerow(["p95_latency_ms", p95_latency])
    writer.writerow(["throughput_captchas_per_second", throughput])
    writer.writerow(["total_evaluation_time_seconds", total_time])


print("\nEvaluation reports saved successfully!")
print("Results folder:", RESULT_DIR)