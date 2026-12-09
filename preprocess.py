
import os
import json
import pretty_midi

# Project paths
MIDI_FOLDER = os.path.join("dataset", "midi_files")
OUTPUT_FOLDER = "models"
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "processed_data.json")

# Duration categories in seconds
DURATION_BINS = [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def get_duration_category(duration):
    """Convert a note duration into its nearest category."""
    return min(
        range(len(DURATION_BINS)),
        key=lambda i: abs(DURATION_BINS[i] - duration)
    )


def process_midi_file(file_path):
    """Extract note pitches and durations from one MIDI file."""
    try:
        midi = pretty_midi.PrettyMIDI(file_path)

        notes = []

        for instrument in midi.instruments:
            if instrument.is_drum:
                continue

            for note in instrument.notes:
                duration = note.end - note.start

                if duration <= 0.05:
                    continue

                notes.append({
                    "pitch": int(note.pitch),
                    "duration": get_duration_category(duration),
                    "start": float(note.start)
                })

        notes.sort(key=lambda item: item["start"])

        # Remove start times after sorting
        for note in notes:
            del note["start"]

        return notes

    except Exception as error:
        print(f"Could not process {file_path}: {error}")
        return []


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    if not os.path.exists(MIDI_FOLDER):
        print(f"Dataset folder not found: {MIDI_FOLDER}")
        return

    midi_files = [
        file for file in os.listdir(MIDI_FOLDER)
        if file.lower().endswith((".mid", ".midi"))
    ]

    if not midi_files:
        print("No MIDI files found!")
        print("Please add MIDI files to dataset/midi_files.")
        return

    all_sequences = []

    print(f"Found {len(midi_files)} MIDI files.\n")

    for filename in midi_files:
        file_path = os.path.join(MIDI_FOLDER, filename)

        print(f"Processing: {filename}")

        notes = process_midi_file(file_path)

        if len(notes) >= 10:
            all_sequences.append({
                "filename": filename,
                "notes": notes
            })
            print(f"  Extracted {len(notes)} notes.")
        else:
            print("  Skipped: not enough usable notes.")

    if not all_sequences:
        print("\nNo usable MIDI sequences were extracted.")
        return

    data = {
        "duration_bins": DURATION_BINS,
        "sequences": all_sequences
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    total_notes = sum(
        len(sequence["notes"]) for sequence in all_sequences
    )

    print("\nPreprocessing completed!")
    print(f"MIDI files processed: {len(all_sequences)}")
    print(f"Total notes extracted: {total_notes}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
