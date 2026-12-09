import os
import copy
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

# -----------------------------
# Configuration
# -----------------------------
DATA_FILE = os.path.join("models", "processed_data.json")
MODEL_FILE = os.path.join("models", "beatrix_lstm.pth")

SEQUENCE_LENGTH = 16
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Dataset preparation
# -----------------------------
class MusicDataset(Dataset):
    def __init__(self, sequences):
        self.samples = []

        for sequence in sequences:
            notes = sequence["notes"]

            for target_index in range(1, len(notes)):
                context = notes[
                    max(0, target_index - SEQUENCE_LENGTH):target_index
                ]

                pitches = [note["pitch"] for note in context]
                durations = [note["duration"] for note in context]

                # Pad the beginning to a fixed length
                padding = SEQUENCE_LENGTH - len(pitches)
                pitches = [0] * padding + pitches
                durations = [0] * padding + durations

                target_pitch = notes[target_index]["pitch"]
                target_duration = notes[target_index]["duration"]

                self.samples.append((
                    pitches,
                    durations,
                    target_pitch,
                    target_duration
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        pitches, durations, target_pitch, target_duration = self.samples[index]

        return (
            torch.tensor(pitches, dtype=torch.long),
            torch.tensor(durations, dtype=torch.long),
            torch.tensor(target_pitch, dtype=torch.long),
            torch.tensor(target_duration, dtype=torch.long)
        )


# -----------------------------
# LSTM Music Model
# -----------------------------
class BeatrixLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.pitch_embedding = nn.Embedding(128, 32)
        self.duration_embedding = nn.Embedding(7, 8)

        self.lstm = nn.LSTM(
            input_size=40,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.pitch_output = nn.Linear(128, 128)
        self.duration_output = nn.Linear(128, 7)

    def forward(self, pitches, durations):
        pitch_features = self.pitch_embedding(pitches)
        duration_features = self.duration_embedding(durations)

        combined = torch.cat(
            (pitch_features, duration_features),
            dim=2
        )

        output, _ = self.lstm(combined)
        last_output = output[:, -1, :]

        pitch_logits = self.pitch_output(last_output)
        duration_logits = self.duration_output(last_output)

        return pitch_logits, duration_logits


# -----------------------------
# Validation
# -----------------------------
def evaluate(model, loader, pitch_loss_function, duration_loss_function):
    """Return validation loss, pitch accuracy and duration accuracy."""
    model.eval()

    total_loss = 0.0
    pitch_correct = 0
    duration_correct = 0
    total_samples = 0

    with torch.no_grad():
        for pitches, durations, targets_pitch, targets_duration in loader:
            pitches = pitches.to(DEVICE)
            durations = durations.to(DEVICE)
            targets_pitch = targets_pitch.to(DEVICE)
            targets_duration = targets_duration.to(DEVICE)

            pitch_predictions, duration_predictions = model(
                pitches,
                durations
            )

            loss = (
                pitch_loss_function(pitch_predictions, targets_pitch)
                + duration_loss_function(
                    duration_predictions,
                    targets_duration
                )
            )

            total_loss += loss.item()

            pitch_correct += (
                pitch_predictions.argmax(dim=1) == targets_pitch
            ).sum().item()

            duration_correct += (
                duration_predictions.argmax(dim=1) == targets_duration
            ).sum().item()

            total_samples += targets_pitch.size(0)

    return (
        total_loss / len(loader),
        pitch_correct / total_samples,
        duration_correct / total_samples
    )


# -----------------------------
# Training
# -----------------------------
def main():
    if not os.path.exists(DATA_FILE):
        print("Processed data not found!")
        print("Run: python preprocess.py")
        return

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    sequences = data.get("sequences", [])

    if not sequences:
        print("No usable MIDI sequences found.")
        return

    dataset = MusicDataset(sequences)

    if len(dataset) == 0:
        print("Not enough notes to train the model.")
        return

    print("BEATRIX - AI MUSIC COMPOSER")
    print("-" * 35)
    print(f"Training samples: {len(dataset)}")
    print(f"Device: {DEVICE}")

    # Create training and validation datasets
    if len(dataset) > 1:
        validation_size = max(1, int(len(dataset) * 0.1))
        training_size = len(dataset) - validation_size

        training_data, validation_data = random_split(
            dataset,
            [training_size, validation_size]
        )
    else:
        training_data = dataset
        validation_data = None

    train_loader = DataLoader(
        training_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = None

    if validation_data is not None:
        validation_loader = DataLoader(
            validation_data,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

    model = BeatrixLSTM().to(DEVICE)

    pitch_loss_function = nn.CrossEntropyLoss()
    duration_loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pitch_accuracy": [],
        "val_duration_accuracy": []
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for pitches, durations, targets_pitch, targets_duration in train_loader:
            pitches = pitches.to(DEVICE)
            durations = durations.to(DEVICE)
            targets_pitch = targets_pitch.to(DEVICE)
            targets_duration = targets_duration.to(DEVICE)

            optimizer.zero_grad()

            pitch_predictions, duration_predictions = model(
                pitches,
                durations
            )

            pitch_loss = pitch_loss_function(
                pitch_predictions,
                targets_pitch
            )

            duration_loss = duration_loss_function(
                duration_predictions,
                targets_duration
            )

            loss = pitch_loss + duration_loss
            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        history["train_loss"].append(round(average_loss, 4))

        message = (
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Training Loss: {average_loss:.4f}"
        )

        if validation_loader is not None:
            val_loss, pitch_acc, duration_acc = evaluate(
                model,
                validation_loader,
                pitch_loss_function,
                duration_loss_function
            )

            history["val_loss"].append(round(val_loss, 4))
            history["val_pitch_accuracy"].append(round(pitch_acc, 4))
            history["val_duration_accuracy"].append(round(duration_acc, 4))

            message += (
                f" | Validation Loss: {val_loss:.4f}"
                f" | Pitch Acc: {pitch_acc * 100:.1f}%"
                f" | Duration Acc: {duration_acc * 100:.1f}%"
            )

            # Keep the best version of the model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_state = copy.deepcopy(model.state_dict())
        else:
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

        print(message)

    # Save the trained model
    os.makedirs("models", exist_ok=True)

    torch.save({
        "model_state_dict": best_state,
        "sequence_length": SEQUENCE_LENGTH,
        "duration_bins": data.get("duration_bins", []),
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": (
            round(best_val_loss, 4) if validation_loader is not None else None
        ),
        "epochs": EPOCHS
    }, MODEL_FILE)

    print("\nTraining completed successfully!")
    if validation_loader is not None:
        print(f"Best epoch: {best_epoch} (validation loss {best_val_loss:.4f})")
    print(f"Model saved to: {MODEL_FILE}")


if __name__ == "__main__":
    main()