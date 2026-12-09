import io
import os
import json
import wave
from datetime import datetime

import numpy as np
import streamlit as st
import pretty_midi
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from generate import load_model, generate_notes


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Beatrix | AI Music Studio",
    page_icon="🎹",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "models/beatrix_lstm.pth"
DATA_PATH = "models/processed_data.json"
OUTPUT_FOLDER = "generated"

DURATION_BINS = [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


# =====================================================
# CUSTOM BLACK / BURGUNDY / WHITE THEME
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700;800;900&family=Inter:wght@400;500;600&family=Space+Mono:wght@400;700&display=swap');

:root {
    --black: #000000;
    --ink: #0B0B0C;
    --surface: #141214;
    --surface-2: #1B181B;
    --burgundy: #6D001A;
    --burgundy-light: #8E0A27;
    --burgundy-glow: rgba(109, 0, 26, 0.45);
    --white: #FFFFFF;
    --text: #E8E6E7;
    --muted: #8F8A8D;
    --border: #2A2428;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(900px 500px at 100% -10%, rgba(109,0,26,0.35), transparent 60%),
        radial-gradient(700px 400px at -10% 110%, rgba(109,0,26,0.18), transparent 60%),
        var(--ink);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* ---------- Typography ---------- */

h1, h2, h3, h4 {
    font-family: 'Montserrat', sans-serif !important;
    color: var(--white) !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
}

h2 { font-size: 1.9rem !important; }

p, label, li {
    color: var(--text);
}

[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
}

hr {
    border-color: var(--border) !important;
}

/* ---------- Sidebar ---------- */

section[data-testid="stSidebar"] {
    background: var(--black);
    border-right: 1px solid var(--burgundy);
}

section[data-testid="stSidebar"] h3 {
    font-size: 0.85rem !important;
    letter-spacing: 3px;
    color: var(--muted) !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 6px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 10px 14px;
    transition: all 0.2s ease;
    width: 100%;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: var(--surface-2);
    border-color: var(--border);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: var(--burgundy);
    border-color: var(--burgundy-light);
    box-shadow: 0 6px 20px var(--burgundy-glow);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
    display: none;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: var(--white) !important;
    font-weight: 600;
    font-family: 'Montserrat', sans-serif;
}

/* ---------- Metrics ---------- */

[data-testid="stMetric"] {
    background: linear-gradient(160deg, var(--surface-2), var(--surface));
    border: 1px solid var(--border);
    border-left: 4px solid var(--burgundy-light);
    border-radius: 14px;
    padding: 18px 20px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: var(--burgundy-light);
}

[data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: var(--white);
    font-family: 'Montserrat', sans-serif;
    font-weight: 800;
}

/* ---------- Buttons ---------- */

.stButton > button {
    background: var(--burgundy);
    color: var(--white);
    border: 1px solid var(--burgundy-light);
    border-radius: 12px;
    font-family: 'Montserrat', sans-serif;
    font-weight: 700;
    letter-spacing: 1px;
    min-height: 48px;
    transition: all 0.25s ease;
}

.stButton > button:hover {
    background: var(--white);
    color: var(--burgundy);
    border-color: var(--white);
    box-shadow: 0 8px 26px var(--burgundy-glow);
    transform: translateY(-2px);
}

.stButton > button:active,
.stButton > button:focus {
    color: var(--burgundy) !important;
    border-color: var(--white) !important;
}

.stDownloadButton > button {
    background: transparent;
    color: var(--white);
    border: 1.5px solid var(--white);
    border-radius: 12px;
    font-family: 'Montserrat', sans-serif;
    font-weight: 700;
    min-height: 44px;
    transition: all 0.25s ease;
}

.stDownloadButton > button:hover {
    background: var(--white);
    color: var(--burgundy);
    border-color: var(--white);
}

/* ---------- Inputs ---------- */

div[data-testid="stSelectbox"] > div,
.stTextInput input {
    background: var(--surface);
    color: var(--white);
    border-color: var(--border);
}

div[data-baseweb="slider"] div[role="slider"] {
    background: var(--white) !important;
    border: 3px solid var(--burgundy) !important;
    box-shadow: 0 0 0 4px var(--burgundy-glow);
}

div[data-testid="stSliderThumbValue"] {
    color: var(--white) !important;
}

/* ---------- Alerts ---------- */

div[data-testid="stAlert"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--burgundy-light);
    border-radius: 12px;
    color: var(--text);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--border) !important;
    background: var(--surface);
    border-radius: 14px !important;
    transition: border-color 0.2s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--burgundy-light) !important;
}

/* ---------- Custom components ---------- */

.brand {
    font-family: 'Montserrat', sans-serif;
    font-size: 30px;
    font-weight: 900;
    color: var(--white);
    letter-spacing: 3px;
}

.brand span {
    color: var(--burgundy-light);
}

.eyebrow {
    color: var(--burgundy-light);
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 6px;
}

.hero {
    background:
        linear-gradient(120deg, rgba(109,0,26,0.95) 0%, rgba(40,0,10,0.95) 60%, #000 100%);
    border: 1px solid var(--burgundy-light);
    border-radius: 20px;
    padding: 34px 38px;
    margin: 6px 0 22px 0;
    box-shadow: 0 18px 50px rgba(109,0,26,0.35);
}

.hero .eyebrow { color: #F2C9D1; }

.hero h1 {
    margin: 4px 0 8px 0;
    font-size: 2.4rem !important;
    font-weight: 900 !important;
}

.hero p {
    color: #F0DADE;
    margin: 0;
    max-width: 640px;
}

.panel {
    background: linear-gradient(160deg, var(--surface-2), var(--surface));
    border: 1px solid var(--border);
    border-top: 3px solid var(--burgundy);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 15px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.panel:hover {
    transform: translateY(-3px);
    border-color: var(--burgundy-light);
}

.panel h2, .panel h3 { margin-top: 4px; }

.panel p { margin: 6px 0; }

.muted {
    color: var(--muted);
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

@st.cache_resource
def get_model():
    return load_model()


def get_dataset_statistics():

    if not os.path.exists(DATA_PATH):
        return 0, 0

    try:
        with open(DATA_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        sequences = data.get("sequences", [])

        total_notes = sum(
            len(sequence.get("notes", []))
            for sequence in sequences
        )

        return len(sequences), total_notes

    except Exception:
        return 0, 0


def create_midi(notes, filename):

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    midi = pretty_midi.PrettyMIDI(initial_tempo=110)

    instrument = pretty_midi.Instrument(
        program=pretty_midi.instrument_name_to_program(
            "Acoustic Grand Piano"
        )
    )

    current_time = 0.0

    for pitch, duration_index in notes:

        duration = DURATION_BINS[int(duration_index)]

        note = pretty_midi.Note(
            velocity=90,
            pitch=int(pitch),
            start=current_time,
            end=current_time + duration
        )

        instrument.notes.append(note)
        current_time += duration

    midi.instruments.append(instrument)

    output_path = os.path.join(OUTPUT_FOLDER, filename)

    midi.write(output_path)

    return output_path, current_time


def create_piano_roll(notes):

    fig, ax = plt.subplots(figsize=(13, 4))

    fig.patch.set_facecolor("#141214")
    ax.set_facecolor("#000000")

    current_time = 0.0

    for pitch, duration_index in notes:

        duration = DURATION_BINS[int(duration_index)]

        rectangle = Rectangle(
            (current_time, int(pitch) - 0.4),
            duration,
            0.8,
            facecolor="#8E0A27",
            edgecolor="#FFFFFF",
            linewidth=0.5,
            alpha=0.95
        )

        ax.add_patch(rectangle)

        current_time += duration

    ax.set_xlim(0, max(current_time, 1))
    ax.set_ylim(35, 90)

    ax.set_xlabel("Musical timeline", color="#FFFFFF")
    ax.set_ylabel("MIDI pitch", color="#FFFFFF")

    ax.tick_params(colors="#FFFFFF")

    for spine in ax.spines.values():
        spine.set_color("#6D001A")

    ax.grid(
        True,
        color="#6D001A",
        alpha=0.5,
        linestyle="--"
    )

    fig.tight_layout()

    return fig


def synthesize_wav(notes, sample_rate=22050):
    """Turn generated notes into piano-like WAV audio (no extra software needed)."""

    tail = 0.6  # lets each note ring out a little after it ends
    total_seconds = sum(DURATION_BINS[int(d)] for _, d in notes) + tail

    audio = np.zeros(int(total_seconds * sample_rate) + 1, dtype=np.float64)

    harmonics = [(1, 1.0), (2, 0.45), (3, 0.25), (4, 0.12), (5, 0.06)]

    current_time = 0.0

    for pitch, duration_index in notes:

        duration = DURATION_BINS[int(duration_index)]
        length = duration + tail

        t = np.arange(int(length * sample_rate)) / sample_rate
        frequency = 440.0 * 2 ** ((int(pitch) - 69) / 12)

        tone = np.zeros_like(t)

        for number, strength in harmonics:
            if frequency * number < sample_rate / 2:
                tone += strength * np.sin(2 * np.pi * frequency * number * t)

        # Quick attack, natural decay
        attack = np.minimum(t / 0.01, 1.0)
        decay = np.exp(-3.2 * t)

        tone *= attack * decay * 0.25

        start = int(current_time * sample_rate)
        end = start + len(tone)

        audio[start:end] += tone[: len(audio) - start]

        current_time += duration

    peak = np.max(np.abs(audio))

    if peak > 0:
        audio = audio / peak * 0.9

    samples = (audio * 32767).astype(np.int16)

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())

    return buffer.getvalue()


def create_loss_graph(history):
    """Training vs validation loss, styled for the Burgundy Noir theme."""

    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    epochs = list(range(1, len(train_loss) + 1))

    fig, ax = plt.subplots(figsize=(13, 4))

    fig.patch.set_facecolor("#141214")
    ax.set_facecolor("#000000")

    ax.plot(
        epochs, train_loss,
        color="#FFFFFF", linewidth=2.2, label="Training loss"
    )

    if val_loss:
        ax.plot(
            epochs, val_loss,
            color="#C4153C", linewidth=2.2, label="Validation loss"
        )

    ax.set_xlabel("Epoch", color="#FFFFFF")
    ax.set_ylabel("Loss", color="#FFFFFF")
    ax.tick_params(colors="#FFFFFF")

    for spine in ax.spines.values():
        spine.set_color("#6D001A")

    ax.grid(True, color="#6D001A", alpha=0.5, linestyle="--")

    legend = ax.legend(facecolor="#141214", edgecolor="#6D001A")

    for text in legend.get_texts():
        text.set_color("#FFFFFF")

    fig.tight_layout()

    return fig


# =====================================================
# SESSION STATE
# =====================================================

if "composition" not in st.session_state:
    st.session_state.composition = None

if "composition_path" not in st.session_state:
    st.session_state.composition_path = None

if "composition_duration" not in st.session_state:
    st.session_state.composition_duration = 0


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">♫ BEA<span>TRIX</span></div>',
        unsafe_allow_html=True
    )

    st.caption("AI MUSIC PRODUCTION STUDIO")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🎹 AI Composer",
            "📚 Music Library",
            "🧠 Model Information"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### 🎛️ STUDIO SETTINGS")

    number_of_notes = st.slider(
        "Composition Length",
        30, 300, 100, 10
    )

    temperature = st.slider(
        "Creativity",
        0.5, 1.5, 0.9, 0.1
    )

    st.caption(
        "Adjust the number of notes and prediction creativity."
    )

    st.divider()

    if os.path.exists(MODEL_PATH):
        st.success("LSTM Model Available")
    else:
        st.error("Model Not Found")

    st.caption("BLACK · BURGUNDY · WHITE")


# =====================================================
# HEADER
# =====================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">YOUR PERSONAL AI MUSIC STUDIO</div>
        <h1>BEATRIX STUDIO.</h1>
        <p>Transform learned musical patterns into new compositions.</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# DASHBOARD
# =====================================================

if page == "🏠 Dashboard":

    dataset_count, total_notes = get_dataset_statistics()

    midi_files = []

    if os.path.exists(OUTPUT_FOLDER):
        midi_files = [
            f for f in os.listdir(OUTPUT_FOLDER)
            if f.lower().endswith(".mid")
        ]

    st.markdown("## Welcome to your studio.")

    st.write(
        "Create, explore and export musical ideas powered by "
        "your own trained LSTM neural network."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MIDI Sources", dataset_count)
    col2.metric("Training Notes", total_notes)
    col3.metric("Compositions", len(midi_files))
    col4.metric(
        "AI Architecture",
        "LSTM"
    )

    st.markdown("## Your Creative Workspace")

    left, right = st.columns([1.5, 1])

    with left:

        st.markdown("""
        <div class="panel">
            <div class="eyebrow">AI MUSIC GENERATION</div>
            <h2>Make something original.</h2>
            <p>
                Use your trained Beatrix model to predict
                new musical note sequences.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "🎵 Open AI Composer",
            use_container_width=True
        ):
            st.session_state["page_navigation"] = "composer"
            st.rerun()

    with right:

        st.markdown("""
        <div class="panel">
            <div class="eyebrow">YOUR STUDIO</div>
            <h3>Burgundy Noir</h3>
            <p class="muted">
                Black interface · Burgundy controls ·
                White typography
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Latest Composition")

    if st.session_state.composition is not None:

        st.write("Your latest generated composition is ready.")

        st.write(
            f"Notes: {len(st.session_state.composition)}"
        )

        if st.button("View Latest Composition"):
            st.session_state["page_navigation"] = "composer"
            st.rerun()

    else:
        st.info(
            "No composition generated in this session yet. "
            "Open AI Composer to create your first track."
        )


# =====================================================
# AI COMPOSER
# =====================================================

elif page == "🎹 AI Composer" or (
    st.session_state.get("page_navigation") == "composer"
):

    st.session_state["page_navigation"] = None

    st.markdown("## AI Composer")

    st.write(
        "Configure your composition and let Beatrix create "
        "a new sequence of musical notes."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Notes Requested", number_of_notes)
    col2.metric("Creativity", f"{temperature:.1f}")
    col3.metric("Instrument", "Grand Piano")

    st.markdown("### Composition Controls")

    if st.button(
        "✨ GENERATE COMPOSITION",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Beatrix is composing your music..."
            ):

                model = get_model()

                notes = generate_notes(
                    model,
                    number_of_notes=number_of_notes,
                    temperature=temperature
                )

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )

                filename = f"beatrix_{timestamp}.mid"

                output_path, duration = create_midi(
                    notes,
                    filename
                )

                st.session_state.composition = notes
                st.session_state.composition_path = output_path
                st.session_state.composition_duration = duration

            st.success("Your composition is ready!")

        except Exception as error:

            st.error(f"Generation failed: {error}")

    # DISPLAY GENERATED MUSIC

    if st.session_state.composition is not None:

        notes = st.session_state.composition
        output_path = st.session_state.composition_path

        st.divider()

        st.markdown("## Your Composition")

        a, b, c = st.columns(3)

        a.metric("Total Notes", len(notes))

        b.metric(
            "Duration",
            f"{st.session_state.composition_duration:.1f} sec"
        )

        c.metric("Instrument", "Piano")

        st.markdown("### 🎹 Piano Roll Visualization")

        st.caption(
            "Each burgundy block represents a generated MIDI note."
        )

        fig = create_piano_roll(notes)

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        st.markdown("### 🔊 Listen to Your Composition")

        wav_bytes = synthesize_wav(notes)

        st.audio(wav_bytes, format="audio/wav")

        st.caption(
            "Preview played with a built-in piano-style synthesizer. "
            "Open the MIDI file in music software for studio-quality sound."
        )

        st.markdown("### Export Composition")

        export_left, export_right = st.columns(2)

        with open(output_path, "rb") as file:

            export_left.download_button(
                "⬇️ DOWNLOAD MIDI",
                data=file.read(),
                file_name=os.path.basename(output_path),
                mime="audio/midi",
                use_container_width=True
            )

        export_right.download_button(
            "⬇️ DOWNLOAD AUDIO (WAV)",
            data=wav_bytes,
            file_name=os.path.splitext(
                os.path.basename(output_path)
            )[0] + ".wav",
            mime="audio/wav",
            use_container_width=True
        )

        st.caption(
            "Open the downloaded MIDI file in compatible "
            "music software to listen to the composition."
        )


# =====================================================
# MUSIC LIBRARY
# =====================================================

elif page == "📚 Music Library":

    st.markdown("## Music Library")

    st.write(
        "Your previously generated Beatrix compositions."
    )

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    files = sorted(
        [
            f for f in os.listdir(OUTPUT_FOLDER)
            if f.lower().endswith(".mid")
        ],
        reverse=True
    )

    if not files:

        st.info(
            "Your library is empty. Generate your first "
            "composition in AI Composer."
        )

    else:

        st.markdown(f"### {len(files)} Saved Compositions")

        for filename in files:

            filepath = os.path.join(
                OUTPUT_FOLDER,
                filename
            )

            with st.container(border=True):

                col1, col2 = st.columns([3, 1])

                with col1:

                    st.markdown(f"**🎵 {filename}**")

                    st.caption("MIDI Composition · Beatrix LSTM")

                with col2:

                    with open(filepath, "rb") as file:

                        st.download_button(
                            "Download",
                            data=file.read(),
                            file_name=filename,
                            mime="audio/midi",
                            key=f"download_{filename}"
                        )


# =====================================================
# MODEL INFORMATION
# =====================================================

elif page == "🧠 Model Information":

    st.markdown("## Beatrix Neural Network")

    st.write(
        "Beatrix uses a custom-trained LSTM neural network "
        "to learn musical pitch and duration patterns."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="panel">
            <div class="eyebrow">MODEL ARCHITECTURE</div>
            <h2>Two-layer LSTM</h2>
            <p>Pitch Embedding: 128 → 32</p>
            <p>Duration Embedding: 7 → 8</p>
            <p>LSTM Input Size: 40</p>
            <p>Hidden Size: 128</p>
            <p>Number of Layers: 2</p>
            <p>Dropout: 0.2</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="panel">
            <div class="eyebrow">OUTPUT LAYERS</div>
            <h2>Dual Prediction</h2>
            <p>Pitch Output: 128 classes</p>
            <p>Duration Output: 7 classes</p>
            <p>Optimizer: Adam</p>
            <p>Loss: Cross Entropy</p>
            <p>Framework: PyTorch</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Model Status")

    if os.path.exists(MODEL_PATH):
        st.success("Trained Beatrix model found.")

        checkpoint = torch_checkpoint = None

        try:
            import torch

            checkpoint = torch.load(
                MODEL_PATH,
                map_location="cpu",
                weights_only=True
            )

            st.write(
                "Saved sequence length:",
                checkpoint.get("sequence_length", "Unknown")
            )

            st.write(
                "Saved vocabulary size:",
                checkpoint.get("vocab_size", "Not applicable")
            )

            history = checkpoint.get("history")

            st.markdown("### Training Results")

            if history and history.get("train_loss"):

                m1, m2, m3, m4 = st.columns(4)

                m1.metric(
                    "Epochs Trained",
                    checkpoint.get("epochs", len(history["train_loss"]))
                )

                m2.metric(
                    "Final Training Loss",
                    f"{history['train_loss'][-1]:.3f}"
                )

                if history.get("val_loss"):

                    m3.metric(
                        "Best Validation Loss",
                        f"{checkpoint.get('best_val_loss', min(history['val_loss'])):.3f}",
                        help=f"Reached at epoch {checkpoint.get('best_epoch', '?')}"
                    )

                    m4.metric(
                        "Pitch Accuracy",
                        f"{history['val_pitch_accuracy'][-1] * 100:.1f}%"
                    )

                fig = create_loss_graph(history)

                st.pyplot(fig, use_container_width=True)

                plt.close(fig)

                st.caption(
                    "Training loss shows how well the model fits the music "
                    "it learned from. Validation loss is measured on unseen "
                    "notes and shows how well it generalises."
                )

            else:
                st.info(
                    "No training history saved yet. Run train.py again "
                    "to record the loss graph and accuracy."
                )

        except Exception as error:
            st.warning(f"Could not read model information: {error}")

    else:
        st.error(
            "Model file not found. Check models/beatrix_lstm.pth."
        )

    st.markdown("### Dataset")

    dataset_count, total_notes = get_dataset_statistics()

    st.write(f"MIDI sequences: {dataset_count}")
    st.write(f"Extracted training notes: {total_notes}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <div class="brand" style="font-size:20px;">
            BEA<span>TRIX</span>
        </div>
        <p class="muted">
            AI MUSIC COMPOSER · POWERED BY PYTORCH & STREAMLIT
        </p>
        <p class="muted">
            BURGUNDY NOIR STUDIO
        </p>
    </div>
    """,
    unsafe_allow_html=True
)