def evaluate_predictions(predictions, actual_labels):

    total = len(actual_labels)
    correct = 0
    correct_characters = 0
    total_characters = 0

    for prediction, actual in zip(predictions, actual_labels):

        if prediction == actual:
            correct += 1

        for predicted_char, actual_char in zip(prediction, actual):
            if predicted_char == actual_char:
                correct_characters += 1

        total_characters += len(actual)

    accuracy = correct / total * 100
    character_accuracy = correct_characters / total_characters * 100

    return {
        "total_samples": total,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "exact_match_accuracy": accuracy,
        "character_accuracy": character_accuracy
    }