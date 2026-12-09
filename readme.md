# 🎹 Beatrix — AI Music Composer

Beatrix is an AI music generation studio. It learns pitch and rhythm patterns from MIDI files using an **LSTM neural network (PyTorch)** and composes brand-new piano melodies, which you can play in your browser, view as a piano roll, and download as MIDI or WAV.

The web interface is built with **Streamlit** and uses a custom **Black · Burgundy · White** theme.

> Built as part of my AI internship at **CodeAlpha**.

---

## 📸 Screenshots



| Dashboard | AI Composer |
|-----------|-------------|
| ![Dashboard](screenshots/Screenshot 2026-12-09 120921.png) | ![Composer](screenshots/Screenshot 2026-12-09 120946.png) |

| Piano Roll | Training Results |
|------------|------------------|
| ![Piano Roll](screenshots/Screenshot 2026-12-09 121014.png) | ![Training](screenshots/Screenshot 2026-12-09 121111.png) |

---

## ✨ Features

- **AI composition** — generates new note sequences (pitch + duration) with a trained LSTM
- **Adjustable controls** — choose the composition length (30–300 notes) and creativity (sampling temperature)
- **Built-in audio player** — listen to the result instantly in the browser, no extra software needed
- **Piano roll visualization** — see every generated note on a timeline
- **Export** — download the composition as a `.mid` or `.wav` file
- **Music library** — browse and re-download all previously generated compositions
- **Model information page** — architecture details, dataset statistics, and a training vs. validation loss graph
- **Professional UI** — custom dark theme with burgundy accents

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[MIDI files] --> B[preprocess.py<br/>extract pitch + duration]
    B --> C[processed_data.json]
    C --> D[train.py<br/>train LSTM]
    D --> E[beatrix_lstm.pth]
    E --> F[generate.py<br/>predict next notes]
    F --> G[app.py<br/>Streamlit studio]
    G --> H[MIDI + WAV + piano roll]
```

1. **Preprocessing** — Every MIDI file is read with `pretty_midi`. Drum tracks and very short notes are removed. Each note keeps its **pitch** (0–127) and its **duration**, which is snapped to the nearest of 7 categories: 0.125, 0.25, 0.5, 0.75, 1.0, 1.5 and 2.0 seconds.
2. **Training** — The model looks at the previous 16 notes and learns to predict the next note's pitch and duration at the same time.
3. **Generation** — Starting from a random seed sequence, the model predicts one note at a time. Each prediction is sampled using a temperature value (higher = more creative and unpredictable, lower = safer and more repetitive) and fed back in to predict the next note.
4. **Output** — The notes are written to a MIDI file, rendered to audio, and drawn as a piano roll.

### Model Architecture

```
 previous 16 notes
   │
   ├── pitch ──► Embedding (128 → 32) ─┐
   │                                   ├─► concat (40) ─► LSTM ─► last output ─┬─► Linear → 128 pitch classes
   └── duration ► Embedding (7 → 8) ───┘      2 layers                       │
                                              hidden 128                     └─► Linear → 7 duration classes
                                              dropout 0.2
```

| Setting | Value |
|---------|-------|
| Framework | PyTorch |
| Sequence length | 16 notes |
| LSTM | 2 layers, hidden size 128, dropout 0.2 |
| Loss | Cross-entropy (pitch loss + duration loss) |
| Optimizer | Adam, learning rate 0.001 |
| Batch size / epochs | 64 / 30 |
| Validation split | 10% |
| Saved model | Epoch with the lowest validation loss |

---

## 📁 Project Structure

```
beatrix/
├── app.py               # Streamlit web interface
├── preprocess.py        # MIDI → processed training data
├── train.py             # Trains the LSTM and saves the best model
├── generate.py          # Model loading and note generation
├── requirements.txt     # Python dependencies
├── .streamlit/
│   └── config.toml      # Theme settings
├── dataset/
│   └── midi_files/      # Put your training .mid files here
├── models/              # processed_data.json and beatrix_lstm.pth (created automatically)
├── generated/           # Generated compositions (created automatically)
└── screenshots/         # Images used in this README
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<rajputrishi2004-commits>/<codeAlpha_musicgeneration>.git
cd <codeAlpha_musicgeneration>
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add training data

Place your MIDI files (`.mid` or `.midi`) inside `dataset/midi_files/`.

### 5. Preprocess the data

```bash
python preprocess.py
```

### 6. Train the model

```bash
python train.py
```

Training prints the training loss, validation loss, and pitch and duration accuracy after every epoch, then saves the best model to `models/beatrix_lstm.pth`.

### 7. Launch the app

```bash
streamlit run app.py
```

Then open the local address shown in your terminal (usually http://localhost:8501).

### Generate without the web app

```bash
python generate.py
```

This creates `generated/beatrix_composition.mid`.

---

## 📊 Results

> Fill this in after your final training run (the numbers are printed at the end of `train.py` and shown on the app's **Model Information** page).

| Metric | Value |
|--------|-------|
| Training samples | _your number_ |
| Epochs | 30 |
| Best validation loss | _your number_ |
| Pitch accuracy (validation) | _your number_ |
| Duration accuracy (validation) | _your number_ |

Pitch accuracy is naturally modest for music generation, because many different notes can sound good after the same context. The loss graph on the Model Information page shows how training and validation loss change across epochs.

---

## 🛠️ Tech Stack

- **Python**
- **PyTorch** — LSTM model
- **pretty_midi** — reading and writing MIDI
- **Streamlit** — web interface
- **Matplotlib** — piano roll and loss graph
- **NumPy** — audio synthesis

---

## 🔮 Future Improvements

- Choose the starting note, key or scale before generating
- Train on specific genres or composers
- Add multi-instrument and chord generation
- Use a Transformer model and compare it with the LSTM
- Higher-quality audio rendering with soundfonts

---

## 👤 Author

**Rishabh**
B.Tech Student, Galgotias University

- GitHub: [rajputrishi2004-commits](https://github.com/rajputrishi2004-commits)
- LinkedIn: www.linkedin.com/in/rishabh-singh-590614384

---

## 📄 License

This project was created for educational purposes. 