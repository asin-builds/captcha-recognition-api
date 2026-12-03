
import csv
from collections import Counter
from pathlib import Path


# Load prediction results
result_dir = Path(__file__).parent / "results"

with open(result_dir / "prediction_details.csv", "r") as file:
    predictions = list(csv.DictReader(file))


incorrect = []
character_errors = Counter()


# Find incorrect predictions
for row in predictions:

    actual = row["actual"]
    predicted = row["predicted"]

    if actual != predicted:
        incorrect.append(row)

        for actual_char, predicted_char in zip(actual, predicted):

            if actual_char != predicted_char:
                character_errors[(actual_char, predicted_char)] += 1


# Save incorrect predictions
with open(result_dir / "incorrect_predictions.csv", "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["filename", "actual", "predicted", "correct", "latency_ms"]
    )

    writer.writeheader()
    writer.writerows(incorrect)


# Print error summary
print("\nCAPTCHA ERROR ANALYSIS")
print("-" * 35)

print("Total incorrect images:", len(incorrect))

print("\nMost common character confusions:")

for (actual, predicted), count in character_errors.most_common(10):
    print(f"{actual} predicted as {predicted}: {count} times")


print("\nIncorrect predictions saved successfully.")
