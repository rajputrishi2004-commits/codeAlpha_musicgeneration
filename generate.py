
import os
import torch
import torch.nn as nn
import pretty_midi

# Configuration
MODEL_FILE = os.path.join("models", "beatrix_lstm.pth")
OUTPUT_FOLDER = "generated"

SEQUENCE_LENGTH = 16
DURATION_BINS = [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

DEVICE = torch.device("cpu")


# Same architecture as train.py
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


# Load trained model
def load_model():

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            "Trained model not found. Run train.py first."
        )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True
    )

    model = BeatrixLSTM().to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


# Sample a predicted value
def sample_prediction(logits, temperature=0.9):

    probabilities = torch.softmax(
        logits / temperature,
        dim=-1
    )

    return torch.multinomial(
        probabilities,
        num_samples=1
    ).item()


# Generate musical notes
def generate_notes(model, number_of_notes=100, temperature=0.9):

    # Random starting sequence
    pitches = torch.randint(
        48, 84, (1, SEQUENCE_LENGTH)
    )

    durations = torch.randint(
        0, 5, (1, SEQUENCE_LENGTH)
    )

    generated = []

    with torch.no_grad():

        for _ in range(number_of_notes):

            pitch_logits, duration_logits = model(
                pitches,
                durations
            )

            next_pitch = sample_prediction(pitch_logits[0], temperature)
            next_duration = sample_prediction(duration_logits[0], temperature)

            generated.append((next_pitch, next_duration))

            new_pitch = torch.tensor([[next_pitch]])
            new_duration = torch.tensor([[next_duration]])

            pitches = torch.cat(
                (pitches[:, 1:], new_pitch), dim=1
            )

            durations = torch.cat(
                (durations[:, 1:], new_duration), dim=1
            )

    return generated


# Save composition as MIDI
def save_as_midi(notes):

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    midi = pretty_midi.PrettyMIDI(initial_tempo=110)

    instrument = pretty_midi.Instrument(
        program=pretty_midi.instrument_name_to_program(
            "Acoustic Grand Piano"
        )
    )

    current_time = 0.0

    for pitch, duration_index in notes:

        duration = DURATION_BINS[duration_index]

        note = pretty_midi.Note(
            velocity=90,
            pitch=int(pitch),
            start=current_time,
            end=current_time + duration
        )

        instrument.notes.append(note)

        current_time += duration

    midi.instruments.append(instrument)

    output_file = os.path.join(
        OUTPUT_FOLDER,
        "beatrix_composition.mid"
    )

    midi.write(output_file)

    print("\nMusic generated successfully!")
    print(f"Saved file: {output_file}")
    print(f"Generated notes: {len(notes)}")


# Main program
def main():

    print("\nBEATRIX AI MUSIC GENERATOR")
    print("--------------------------")

    model = load_model()

    print("Trained LSTM model loaded successfully!")

    notes = generate_notes(model, number_of_notes=100)

    save_as_midi(notes)


if __name__ == "__main__":
    main()
