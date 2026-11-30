"""CodeAlpha AI Music Generation Studio — Single-file Flask & LSTM Backend."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from flask import Flask, jsonify, render_template, request, send_file
from music21 import chord, corpus, instrument, note, stream, tempo

# ---------------------------------------------------------------------------
# Runtime Paths (stored in OS temp directory to keep project folder clean)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = Path(tempfile.gettempdir()) / "codealpha_musicgen_runtime"
MODELS_DIR = RUNTIME_DIR / "models"
OUTPUT_DIR = RUNTIME_DIR / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KERAS_MODEL_FILE = "music_lstm.keras"
TORCH_MODEL_FILE = "music_lstm.pt"
MAPPINGS_FILE = "note_mappings.json"
HISTORY_FILE = "training_history.json"
SEQUENCE_LENGTH = 24
DEFAULT_EPOCHS = 18

SUPPORTED_GENRES = ("classical", "jazz", "piano", "ambient", "electronic")

GENRE_PROFILES: Dict[str, Dict[str, object]] = {
    "classical": {"label": "Classical", "instrument": instrument.Piano, "tempo_offset": 0},
    "jazz": {"label": "Jazz", "instrument": instrument.ElectricPiano, "tempo_offset": 8},
    "piano": {"label": "Piano", "instrument": instrument.Piano, "tempo_offset": -4},
    "ambient": {"label": "Ambient", "instrument": instrument.StringInstrument, "tempo_offset": -14},
    "electronic": {"label": "Electronic", "instrument": instrument.Harpsichord, "tempo_offset": 14},
}

SUPPORTED_MOODS: Dict[str, Dict[str, object]] = {
    "relaxing": {
        "label": "Relaxing",
        "tempo_bpm": 82,
        "temperature": 0.80,
        "note_step": 0.75,
        "note_duration": 1.0,
        "velocity": 72,
    },
    "happy": {
        "label": "Happy",
        "tempo_bpm": 120,
        "temperature": 0.95,
        "note_step": 0.50,
        "note_duration": 0.55,
        "velocity": 95,
    },
    "sad": {
        "label": "Sad",
        "tempo_bpm": 72,
        "temperature": 0.78,
        "note_step": 0.75,
        "note_duration": 0.95,
        "velocity": 68,
    },
    "energetic": {
        "label": "Energetic",
        "tempo_bpm": 138,
        "temperature": 1.08,
        "note_step": 0.375,
        "note_duration": 0.40,
        "velocity": 108,
    },
    "peaceful": {
        "label": "Peaceful",
        "tempo_bpm": 68,
        "temperature": 0.72,
        "note_step": 1.0,
        "note_duration": 1.25,
        "velocity": 64,
    },
}

app = Flask(__name__, static_folder="static", template_folder="templates")

_job_lock = threading.Lock()
_job_state: Dict[str, object] = {
    "running": False,
    "stage": "idle",
    "message": "Ready. Select genre, mood, and duration, then click Generate Music.",
    "epoch": 0,
    "total_epochs": 0,
    "loss": None,
    "accuracy": None,
    "progress_percent": 0,
    "latest_result": None,
    "error": None,
}


def _update_job(updates: Dict[str, object]) -> None:
    with _job_lock:
        _job_state.update(updates)


def _get_job() -> Dict[str, object]:
    with _job_lock:
        return dict(_job_state)


# ---------------------------------------------------------------------------
# Built-In Musical Training Dataset Preparation (Music21 + NumPy)
# ---------------------------------------------------------------------------
def _events_to_tokens(events: Sequence[Tuple[object, float]]) -> List[str]:
    """Convert raw note/chord pattern tuples into Music21 token strings."""
    tokens: List[str] = []
    for item, _ in events:
        if isinstance(item, (list, tuple)):
            c = chord.Chord(list(item))
            tokens.append(".".join(str(n) for n in c.normalOrder))
        else:
            n = note.Note(str(item))
            tokens.append(str(n.pitch))
    return tokens


def _extract_tokens_from_score(score_stream) -> List[str]:
    """Extract Note and Chord tokens from a Music21 stream."""
    tokens: List[str] = []
    for element in score_stream.flatten().notes:
        if isinstance(element, note.Note):
            tokens.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            tokens.append(".".join(str(n) for n in element.normalOrder))
    return tokens


def build_builtin_genre_notes() -> Dict[str, List[str]]:
    """Build in-memory musical training sequences from public-domain & original motifs."""
    notes_by_genre: Dict[str, List[str]] = {}

    # 1. Classical: Public-domain Bach chorales from Music21 corpus + cadence motif
    classical_tokens: List[str] = []
    for bwv in ("bach/bwv66.6", "bach/bwv67.4"):
        try:
            score = corpus.parse(bwv)
            classical_tokens.extend(_extract_tokens_from_score(score))
        except Exception:
            pass
    classical_motif = [
        ("C4", 0.5), ("E4", 0.5), ("G4", 0.5), ("E4", 0.5),
        ("C5", 0.5), ("G4", 0.5), ("E4", 0.5), ("C4", 0.5),
        ("D4", 0.5), ("F4", 0.5), ("A4", 0.5), ("F4", 0.5),
        ("G4", 0.5), ("B4", 0.5), ("D5", 0.5), ("B4", 0.5),
        (["C4", "E4", "G4"], 1.0), (["F3", "A3", "C4"], 1.0),
        (["G3", "B3", "D4"], 1.0), (["C4", "E4", "G4"], 2.0),
    ] * 3
    classical_tokens.extend(_events_to_tokens(classical_motif))
    notes_by_genre["classical"] = classical_tokens

    # 2. Jazz: ii-V-I 7th voicings, chromatic enclosures, and blues walk
    jazz_events = [
        (["D4", "F4", "A4", "C5"], 1.0), ("E4", 0.5), ("F4", 0.5), ("A4", 0.5), ("C5", 0.5),
        (["G3", "B3", "D4", "F4"], 1.0), ("B4", 0.5), ("A4", 0.5), ("F4", 0.5), ("D4", 0.5),
        (["C4", "E4", "G4", "B4"], 1.5), ("E5", 0.5), ("D5", 0.5), ("C5", 0.5),
        (["A3", "C4", "E4", "G4"], 1.0), ("G4", 0.5), ("E4", 0.5), ("D4", 0.5), ("C4", 0.5),
        ("C3", 0.5), ("E3", 0.5), ("G3", 0.5), ("A3", 0.5), ("Bb3", 0.5), ("A3", 0.5),
        (["C4", "E4", "Bb4"], 1.0), ("Eb5", 0.5), ("E5", 0.5), ("G5", 0.5), ("E5", 0.5),
        (["F3", "A3", "C4", "Eb4"], 1.0), ("C5", 0.5), ("Bb4", 0.5), ("A4", 0.5), ("G4", 0.5),
        (["C4", "E4", "G4", "Bb4"], 1.5),
    ] * 3
    notes_by_genre["jazz"] = _events_to_tokens(jazz_events)

    # 3. Piano: Flowing arpeggios and lyrical right-hand melodies
    piano_events = [
        ("A3", 0.5), ("E4", 0.5), ("A4", 0.5), ("C5", 0.5), ("B4", 0.5), ("A4", 0.5),
        ("F3", 0.5), ("C4", 0.5), ("F4", 0.5), ("A4", 0.5), ("G4", 0.5), ("F4", 0.5),
        ("C3", 0.5), ("G3", 0.5), ("C4", 0.5), ("E4", 0.5), ("G4", 0.5), ("E4", 0.5),
        ("G3", 0.5), ("D4", 0.5), ("G4", 0.5), ("B4", 0.5), ("D5", 0.5), ("B4", 0.5),
        (["A3", "C4", "E4"], 1.0), ("E5", 0.5), ("C5", 0.5),
        (["F3", "A3", "C4"], 1.0), ("D5", 0.5), ("C5", 0.5),
        ("C4", 0.5), ("G4", 0.5), ("D5", 0.5), ("E5", 0.5), ("D5", 0.5), ("G4", 0.5),
        (["C4", "E4", "G4", "D5"], 1.5),
    ] * 3
    notes_by_genre["piano"] = _events_to_tokens(piano_events)

    # 4. Ambient: Lush add9/sus2 pads and open fifths
    ambient_events = [
        (["C3", "G3", "D4", "E4"], 2.0), ("G4", 1.0), ("D5", 1.0),
        (["A2", "E3", "B3", "C4"], 2.0), ("E4", 1.0), ("B4", 1.0),
        (["F3", "C4", "G4", "A4"], 2.0), ("C5", 1.0), ("G4", 1.0),
        (["G3", "D4", "A4", "B4"], 2.0), ("D5", 1.0), ("A4", 1.0),
        (["D3", "A3", "E4"], 1.5), ("A4", 1.0), ("F#4", 1.0),
        (["B2", "F#3", "C#4"], 1.5), ("F#4", 1.0), ("D4", 1.0),
        (["E3", "B3", "G4"], 1.5), ("B4", 1.0), ("E5", 1.5),
    ] * 3
    notes_by_genre["ambient"] = _events_to_tokens(ambient_events)

    # 5. Electronic: Rhythmic synth arpeggios and octave bass leaps
    electronic_events = [
        ("A2", 0.25), ("A3", 0.25), ("C4", 0.25), ("E4", 0.25),
        ("A4", 0.25), ("E4", 0.25), ("C4", 0.25), ("A3", 0.25),
        ("F2", 0.25), ("F3", 0.25), ("A3", 0.25), ("C4", 0.25),
        ("F4", 0.25), ("C4", 0.25), ("A3", 0.25), ("F3", 0.25),
        ("C3", 0.25), ("G3", 0.25), ("C4", 0.25), ("E4", 0.25),
        ("G4", 0.25), ("E4", 0.25), ("C4", 0.25), ("G3", 0.25),
        ("E3", 0.25), ("E4", 0.25), ("G4", 0.25), ("B4", 0.25),
        ("D5", 0.25), ("B4", 0.25), ("G4", 0.25), ("E4", 0.25),
        (["A3", "E4", "A4"], 0.5), (["G3", "D4", "G4"], 0.5),
    ] * 3
    notes_by_genre["electronic"] = _events_to_tokens(electronic_events)

    return notes_by_genre


def prepare_training_sequences(sequence_length: int = SEQUENCE_LENGTH) -> Dict[str, object]:
    """Encode built-in genre sequences into normalized LSTM input/output arrays."""
    notes_by_genre = build_builtin_genre_notes()
    all_notes: List[str] = []
    for genre in SUPPORTED_GENRES:
        all_notes.extend(notes_by_genre[genre])

    pitchnames = sorted(set(all_notes))
    n_vocab = len(pitchnames)
    note_to_int = {token: idx for idx, token in enumerate(pitchnames)}
    int_to_note = {str(idx): token for idx, token in enumerate(pitchnames)}

    network_input: List[List[int]] = []
    network_output: List[int] = []
    for i in range(0, len(all_notes) - sequence_length):
        seq_in = all_notes[i : i + sequence_length]
        seq_out = all_notes[i + sequence_length]
        network_input.append([note_to_int[tok] for tok in seq_in])
        network_output.append(note_to_int[seq_out])

    x_array = np.reshape(network_input, (len(network_input), sequence_length, 1)).astype("float32")
    x_array = x_array / float(n_vocab)
    y_array = np.asarray(network_output, dtype="int32")

    seed_sequences_by_genre: Dict[str, List[List[int]]] = {}
    for genre, tokens in notes_by_genre.items():
        step = max(1, (len(tokens) - sequence_length) // 20)
        seeds = [
            [note_to_int[t] for t in tokens[idx : idx + sequence_length]]
            for idx in range(0, len(tokens) - sequence_length, step)
        ][:20]
        if seeds:
            seed_sequences_by_genre[genre] = seeds

    return {
        "x": x_array,
        "y": y_array,
        "n_vocab": n_vocab,
        "sequence_length": sequence_length,
        "n_patterns": len(network_input),
        "total_notes": len(all_notes),
        "pitchnames": pitchnames,
        "note_to_int": note_to_int,
        "int_to_note": int_to_note,
        "available_genres": sorted(seed_sequences_by_genre.keys()),
        "seed_sequences_by_genre": seed_sequences_by_genre,
    }


# ---------------------------------------------------------------------------
# LSTM Model Definition & Automatic Training (TensorFlow/Keras + PyTorch)
# ---------------------------------------------------------------------------
def detect_backend() -> str:
    """Use TensorFlow/Keras when installed; fall back to PyTorch LSTM on Python 3.14+."""
    if importlib.util.find_spec("tensorflow") is not None:
        os.environ.setdefault("KERAS_BACKEND", "tensorflow")
        return "tensorflow"
    if (
        importlib.util.find_spec("keras") is not None
        and importlib.util.find_spec("h5py") is not None
        and importlib.util.find_spec("torch") is not None
    ):
        os.environ.setdefault("KERAS_BACKEND", "torch")
        return "keras-torch"
    if importlib.util.find_spec("torch") is not None:
        return "pytorch"
    raise ImportError("Install 'tensorflow' (Python 3.10-3.13) or 'torch' (Python 3.14+).")


def _get_keras():
    backend = detect_backend()
    if backend == "tensorflow":
        try:
            from tensorflow import keras  # type: ignore

            return keras
        except Exception:
            pass
    import keras  # type: ignore

    return keras


def _build_pytorch_lstm(n_vocab: int, rnn_units: int = 128, dropout_rate: float = 0.25):
    import torch.nn as nn  # type: ignore

    class PyTorchMusicLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=1,
                hidden_size=rnn_units,
                num_layers=2,
                batch_first=True,
                dropout=dropout_rate,
            )
            self.norm = nn.LayerNorm(rnn_units)
            self.drop = nn.Dropout(dropout_rate)
            self.fc1 = nn.Linear(rnn_units, 128)
            self.act = nn.ReLU()
            self.fc_out = nn.Linear(128, n_vocab)

        def forward(self, x):
            out, _ = self.lstm(x)
            h = self.drop(self.norm(out[:, -1, :]))
            h = self.drop(self.act(self.fc1(h)))
            return self.fc_out(h)

    return PyTorchMusicLSTM()


def get_model_status() -> Dict[str, object]:
    """Check if a valid trained LSTM checkpoint exists in runtime storage."""
    mappings_path = MODELS_DIR / MAPPINGS_FILE
    history_path = MODELS_DIR / HISTORY_FILE
    keras_path = MODELS_DIR / KERAS_MODEL_FILE
    torch_path = MODELS_DIR / TORCH_MODEL_FILE

    if not mappings_path.exists() or not history_path.exists():
        return {"is_trained": False, "backend": None}

    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
        mappings = json.loads(mappings_path.read_text(encoding="utf-8"))
    except Exception:
        return {"is_trained": False, "backend": None}

    active_backend = detect_backend()
    saved_backend = str(history.get("backend") or "")
    has_checkpoint = (
        (saved_backend in {"tensorflow", "keras-torch"} and keras_path.exists() and active_backend in {"tensorflow", "keras-torch"})
        or (saved_backend == "pytorch" and torch_path.exists() and active_backend == "pytorch")
    )
    genres_ok = all(g in (mappings.get("available_genres") or []) for g in SUPPORTED_GENRES)
    is_trained = bool(history.get("trained")) and has_checkpoint and genres_ok

    return {
        "is_trained": is_trained,
        "backend": saved_backend if is_trained else None,
        "history": history if is_trained else {},
    }


def train_model_automatically(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = 32,
    rnn_units: int = 128,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """Preprocess built-in sequences, train the LSTM model, and persist weights."""
    start_time = time.time()
    if progress_callback:
        progress_callback(
            {
                "stage": "preprocessing",
                "message": "Preparing built-in musical training sequences...",
                "epoch": 0,
                "total_epochs": epochs,
                "progress_percent": 12,
            }
        )

    prep = prepare_training_sequences(sequence_length=SEQUENCE_LENGTH)
    mappings_payload = {
        "n_vocab": prep["n_vocab"],
        "sequence_length": prep["sequence_length"],
        "pitchnames": prep["pitchnames"],
        "note_to_int": prep["note_to_int"],
        "int_to_note": prep["int_to_note"],
        "available_genres": prep["available_genres"],
        "seed_sequences_by_genre": prep["seed_sequences_by_genre"],
        "total_notes": prep["total_notes"],
        "total_patterns": prep["n_patterns"],
    }
    (MODELS_DIR / MAPPINGS_FILE).write_text(json.dumps(mappings_payload, indent=2), encoding="utf-8")

    x_train: np.ndarray = prep["x"]  # type: ignore[assignment]
    y_train: np.ndarray = prep["y"]  # type: ignore[assignment]
    n_vocab = int(prep["n_vocab"])
    seq_len = int(prep["sequence_length"])
    backend = detect_backend()
    epoch_logs: List[Dict[str, float]] = []

    if progress_callback:
        progress_callback(
            {
                "stage": "training",
                "message": f"Training LSTM ({backend}) on {prep['n_patterns']} sequences...",
                "epoch": 0,
                "total_epochs": epochs,
                "progress_percent": 18,
            }
        )

    if backend in {"tensorflow", "keras-torch"}:
        keras = _get_keras()
        layers = keras.layers
        model = keras.Sequential(
            [
                layers.Input(shape=(seq_len, 1)),
                layers.LSTM(rnn_units, return_sequences=True),
                layers.Dropout(0.25),
                layers.LSTM(rnn_units, return_sequences=True),
                layers.Dropout(0.25),
                layers.LSTM(max(64, rnn_units // 2)),
                layers.BatchNormalization(),
                layers.Dropout(0.25),
                layers.Dense(128, activation="relu"),
                layers.Dropout(0.2),
                layers.Dense(n_vocab, activation="softmax"),
            ]
        )
        model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

        class ProgressCb(keras.callbacks.Callback):
            def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
                logs = logs or {}
                loss_val = float(logs.get("loss", 0.0))
                acc_val = float(logs.get("accuracy", 0.0))
                epoch_logs.append({"epoch": epoch + 1, "loss": round(loss_val, 4), "accuracy": round(acc_val, 4)})
                if progress_callback:
                    pct = 18 + int(((epoch + 1) / epochs) * 58)
                    progress_callback(
                        {
                            "stage": "training",
                            "message": f"Training LSTM — Epoch {epoch + 1}/{epochs} (loss: {loss_val:.4f})",
                            "epoch": epoch + 1,
                            "total_epochs": epochs,
                            "loss": round(loss_val, 4),
                            "accuracy": round(acc_val, 4),
                            "progress_percent": min(76, pct),
                        }
                    )

        model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, shuffle=True, verbose=1, callbacks=[ProgressCb()])
        model.save(str(MODELS_DIR / KERAS_MODEL_FILE))
    else:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        from torch.utils.data import DataLoader, TensorDataset  # type: ignore

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _build_pytorch_lstm(n_vocab=n_vocab, rnn_units=rnn_units).to(device)
        loader = DataLoader(
            TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
            batch_size=batch_size,
            shuffle=True,
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            correct = 0
            count = 0
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                bsz = by.size(0)
                total_loss += float(loss.item()) * bsz
                correct += int((logits.argmax(dim=1) == by).sum().item())
                count += bsz

            avg_loss = total_loss / max(1, count)
            avg_acc = correct / max(1, count)
            epoch_logs.append({"epoch": epoch + 1, "loss": round(avg_loss, 4), "accuracy": round(avg_acc, 4)})
            if progress_callback:
                pct = 18 + int(((epoch + 1) / epochs) * 58)
                progress_callback(
                    {
                        "stage": "training",
                        "message": f"Training LSTM — Epoch {epoch + 1}/{epochs} (loss: {avg_loss:.4f})",
                        "epoch": epoch + 1,
                        "total_epochs": epochs,
                        "loss": round(avg_loss, 4),
                        "accuracy": round(avg_acc, 4),
                        "progress_percent": min(76, pct),
                    }
                )

        torch.save(
            {"state_dict": model.cpu().state_dict(), "n_vocab": n_vocab, "rnn_units": rnn_units},
            str(MODELS_DIR / TORCH_MODEL_FILE),
        )

    history_payload = {
        "trained": True,
        "backend": backend,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "epochs": epochs,
        "n_vocab": n_vocab,
        "total_patterns": prep["n_patterns"],
        "final_loss": epoch_logs[-1]["loss"] if epoch_logs else None,
        "final_accuracy": epoch_logs[-1]["accuracy"] if epoch_logs else None,
    }
    (MODELS_DIR / HISTORY_FILE).write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    return history_payload


# ---------------------------------------------------------------------------
# Audio Renderer Detection & MIDI/Audio Generation
# ---------------------------------------------------------------------------
def _find_soundfont() -> Optional[Path]:
    env_sf = os.environ.get("SOUNDFONT_PATH", "").strip()
    if env_sf:
        p = Path(env_sf)
        if p.is_file() and p.suffix.lower() in {".sf2", ".sf3"}:
            return p
    for directory in (BASE_DIR, BASE_DIR / "soundfonts", Path("C:/soundfonts"), Path("C:/ProgramData/soundfonts")):
        if directory.exists():
            for ext in ("*.sf2", "*.sf3"):
                matches = sorted(directory.glob(ext))
                if matches:
                    return matches[0]
    return None


def check_audio_status() -> Dict[str, object]:
    """Report available audio synthesis and optional MP3 conversion tools."""
    fluidsynth_bin = shutil.which("fluidsynth")
    timidity_bin = shutil.which("timidity")
    ffmpeg_bin = shutil.which("ffmpeg")
    lame_bin = shutil.which("lame")
    soundfont = _find_soundfont()

    if fluidsynth_bin and soundfont:
        renderer = "fluidsynth"
        binary = fluidsynth_bin
    elif timidity_bin:
        renderer = "timidity"
        binary = timidity_bin
    else:
        renderer = "prettymidi-synth"
        binary = None

    mp3_encoder = "ffmpeg" if ffmpeg_bin else ("lame" if lame_bin else None)
    output_format = "MP3 & WAV" if mp3_encoder else "WAV"

    if renderer in {"fluidsynth", "timidity"}:
        msg = f"Playable {output_format} audio ready via {renderer}."
    else:
        msg = (
            f"Playable {output_format} audio ready via built-in PrettyMIDI polyphonic synthesizer. "
            "(Optional: install FluidSynth + a .sf2 SoundFont for SoundFont instruments.)"
        )

    return {
        "available": True,
        "mp3_available": bool(mp3_encoder),
        "renderer": renderer,
        "binary": binary,
        "soundfont_path": str(soundfont) if soundfont else None,
        "mp3_encoder": mp3_encoder,
        "mp3_binary": ffmpeg_bin or lame_bin,
        "message": msg,
    }


def _synthesize_pretty_midi_to_wav(pm: pretty_midi.PrettyMIDI, wav_path: Path, genre: str) -> None:
    """Render PrettyMIDI note events into a real 44.1kHz 16-bit PCM WAV file using NumPy."""
    sample_rate = 44100
    end_time = float(pm.get_end_time())
    if end_time <= 0.0:
        raise RuntimeError("Generated sequence contains no playable note duration.")

    total_samples = int((end_time + 0.6) * sample_rate)
    mix = np.zeros(total_samples, dtype="float64")

    harmonic_profiles = {
        "classical": ((1.0, 0.42, 0.20, 0.10), 0.015, 3.2),
        "piano": ((1.0, 0.48, 0.22, 0.12), 0.012, 3.0),
        "jazz": ((1.0, 0.35, 0.18, 0.08, 0.05), 0.018, 2.5),
        "ambient": ((1.0, 0.30, 0.14, 0.06), 0.160, 0.8),
        "electronic": ((1.0, 0.50, 0.32, 0.18, 0.10), 0.008, 2.2),
    }
    harmonics, attack_sec, decay_rate = harmonic_profiles.get(genre, harmonic_profiles["classical"])

    rendered_notes = 0
    for inst in pm.instruments:
        for n in inst.notes:
            start_idx = max(0, int(n.start * sample_rate))
            # Allow natural tail decay slightly past note.end for smooth musical phrasing.
            tail_sec = 0.25 if genre == "ambient" else 0.12
            dur_sec = max(0.05, (n.end - n.start) + tail_sec)
            n_samples = min(total_samples - start_idx, int(dur_sec * sample_rate))
            if n_samples <= 10:
                continue

            t = np.arange(n_samples, dtype="float64") / sample_rate
            freq = float(pretty_midi.note_number_to_hz(n.pitch))

            tone = np.zeros(n_samples, dtype="float64")
            for idx_h, amp_h in enumerate(harmonics, start=1):
                if freq * idx_h < (sample_rate * 0.45):
                    tone += amp_h * np.sin(2.0 * np.pi * freq * idx_h * t)

            attack_samples = max(1, min(n_samples // 3, int(attack_sec * sample_rate)))
            release_samples = max(1, min(n_samples // 2, int(0.08 * sample_rate)))
            envelope = np.exp(-decay_rate * t)
            envelope[:attack_samples] *= np.linspace(0.0, 1.0, attack_samples)
            envelope[-release_samples:] *= np.linspace(1.0, 0.0, release_samples)

            gain = (float(n.velocity) / 127.0) * 0.35
            mix[start_idx : start_idx + n_samples] += tone * envelope * gain
            rendered_notes += 1

    if rendered_notes == 0 or float(np.max(np.abs(mix))) < 1e-6:
        raise RuntimeError("No audible notes were synthesized from the generated sequence.")

    # Soft normalize to prevent clipping while preserving dynamic expression.
    peak = float(np.max(np.abs(mix)))
    normalized = (mix / peak) * 0.88
    pcm_int16 = np.clip(normalized * 32767.0, -32767, 32767).astype("<i2")

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())


def _render_audio_files(
    pm: pretty_midi.PrettyMIDI,
    midi_path: Path,
    wav_path: Path,
    mp3_path: Path,
    genre: str,
) -> Dict[str, object]:
    """Render playable WAV (via FluidSynth/TiMidity++ or PrettyMIDI synth) and optional MP3."""
    status = check_audio_status()
    used_renderer = str(status["renderer"])

    if used_renderer in {"fluidsynth", "timidity"}:
        try:
            if used_renderer == "fluidsynth":
                cmd = [str(status["binary"]), "-ni", str(status["soundfont_path"]), str(midi_path), "-F", str(wav_path), "-r", "44100"]
            else:
                cmd = [str(status["binary"]), str(midi_path), "-Ow", "-o", str(wav_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 100:
                wav_path.unlink(missing_ok=True)
                used_renderer = "prettymidi-synth"
        except Exception:
            wav_path.unlink(missing_ok=True)
            used_renderer = "prettymidi-synth"

    if used_renderer == "prettymidi-synth":
        _synthesize_pretty_midi_to_wav(pm=pm, wav_path=wav_path, genre=genre)

    if not wav_path.exists() or wav_path.stat().st_size <= 44:
        raise RuntimeError("Audio synthesis failed to produce a valid WAV file.")

    mp3_ok = False
    if status.get("mp3_encoder") and status.get("mp3_binary"):
        try:
            mp3_cmd = (
                [str(status["mp3_binary"]), "-y", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)]
                if status["mp3_encoder"] == "ffmpeg"
                else [str(status["mp3_binary"]), "-V2", str(wav_path), str(mp3_path)]
            )
            res = subprocess.run(mp3_cmd, capture_output=True, text=True, timeout=60, check=False)
            if res.returncode == 0 and mp3_path.exists() and mp3_path.stat().st_size > 0:
                mp3_ok = True
            else:
                mp3_path.unlink(missing_ok=True)
        except Exception:
            mp3_path.unlink(missing_ok=True)

    playable_filename = mp3_path.name if mp3_ok else wav_path.name
    audio_format = "MP3" if mp3_ok else "WAV"

    return {
        "audio_available": True,
        "mp3_available": mp3_ok,
        "audio_filename": playable_filename,
        "audio_format": audio_format,
        "audio_url": f"/api/audio/{playable_filename}",
        "download_url": f"/api/download/audio/{playable_filename}",
        "wav_filename": wav_path.name,
        "mp3_filename": mp3_path.name if mp3_ok else None,
        "audio_renderer": used_renderer,
        "audio_message": f"Audio rendered as {audio_format} using {used_renderer}.",
    }


def _sample_with_temperature(probabilities: np.ndarray, temperature: float) -> int:
    probs = np.maximum(np.asarray(probabilities, dtype="float64"), 1e-9)
    probs = probs / np.sum(probs)
    if temperature <= 0.1:
        return int(np.argmax(probs))
    logits = np.log(probs) / float(temperature)
    logits -= np.max(logits)
    exp_vals = np.exp(logits)
    renorm = exp_vals / np.sum(exp_vals)
    return int(np.random.choice(len(renorm), p=renorm))


def run_automatic_generation(
    genre: str,
    mood: str,
    duration_seconds: int,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """Ensure LSTM model is trained, generate new music, write MIDI, and render audio if possible."""
    status = get_model_status()
    if not status["is_trained"]:
        train_model_automatically(progress_callback=progress_callback)

    if progress_callback:
        progress_callback(
            {
                "stage": "generating",
                "message": f"Generating original {genre.title()} ({mood.title()}) track with LSTM...",
                "progress_percent": 82,
            }
        )

    mappings = json.loads((MODELS_DIR / MAPPINGS_FILE).read_text(encoding="utf-8"))
    history = json.loads((MODELS_DIR / HISTORY_FILE).read_text(encoding="utf-8"))
    backend = str(history["backend"])
    n_vocab = int(mappings["n_vocab"])
    seq_len = int(mappings["sequence_length"])
    int_to_note: Dict[str, str] = mappings["int_to_note"]

    if backend in {"tensorflow", "keras-torch"}:
        keras = _get_keras()
        model = keras.models.load_model(str(MODELS_DIR / KERAS_MODEL_FILE))
    else:
        import torch  # type: ignore

        ckpt = torch.load(str(MODELS_DIR / TORCH_MODEL_FILE), map_location="cpu", weights_only=True)
        model = _build_pytorch_lstm(n_vocab=int(ckpt["n_vocab"]), rnn_units=int(ckpt["rnn_units"]))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

    mood_cfg = SUPPORTED_MOODS[mood]
    genre_cfg = GENRE_PROFILES[genre]
    tempo_bpm = max(56, min(176, int(mood_cfg["tempo_bpm"]) + int(genre_cfg["tempo_offset"])))
    temperature = float(mood_cfg["temperature"])
    note_step = float(mood_cfg["note_step"])
    note_duration = float(mood_cfg["note_duration"])
    velocity = int(mood_cfg["velocity"])

    target_steps = max(24, min(320, round((duration_seconds * (tempo_bpm / 60.0)) / note_step)))
    seeds = mappings["seed_sequences_by_genre"][genre]
    pattern = list(random.choice(seeds))
    generated_tokens: List[str] = []

    for _ in range(target_steps):
        arr = np.reshape(pattern, (1, seq_len, 1)).astype("float32") / float(n_vocab)
        if backend in {"tensorflow", "keras-torch"}:
            probs = np.asarray(model.predict(arr, verbose=0)[0], dtype="float64")
        else:
            import torch  # type: ignore

            with torch.no_grad():
                logits = model(torch.tensor(arr, dtype=torch.float32))
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        idx = _sample_with_temperature(probs, temperature=temperature)
        generated_tokens.append(int_to_note[str(idx)])
        pattern.append(idx)
        pattern = pattern[1:]

    if progress_callback:
        progress_callback(
            {
                "stage": "rendering",
                "message": "Rendering generated composition into playable audio...",
                "progress_percent": 92,
            }
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    base_name = f"ai_{genre}_{mood}_{timestamp}"
    midi_path = OUTPUT_DIR / f"{base_name}.mid"

    music_stream = stream.Stream()
    inst_cls = genre_cfg["instrument"]
    music_stream.append(inst_cls())  # type: ignore[operator]
    music_stream.append(tempo.MetronomeMark(number=tempo_bpm))

    offset = 0.0
    for token in generated_tokens:
        if "." in token or token.isdigit():
            try:
                pitches = [int(p) for p in token.split(".") if p != ""]
                chord_notes = []
                for p in pitches:
                    cn = note.Note(p)
                    cn.volume.velocity = velocity
                    cn.storedInstrument = inst_cls()  # type: ignore[operator]
                    chord_notes.append(cn)
                if chord_notes:
                    c = chord.Chord(chord_notes)
                    c.quarterLength = max(0.25, note_duration * 1.2)
                    c.offset = offset
                    music_stream.append(c)
            except Exception:
                pass
        else:
            try:
                n = note.Note(token)
                n.quarterLength = note_duration
                n.volume.velocity = velocity
                n.offset = offset
                n.storedInstrument = inst_cls()  # type: ignore[operator]
                music_stream.append(n)
            except Exception:
                pass
        offset += note_step

    music_stream.write("midi", fp=str(midi_path))
    if not midi_path.exists() or midi_path.stat().st_size == 0:
        raise RuntimeError("Failed to synthesize musical sequence.")

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    pitches = [n.pitch for inst in pm.instruments for n in inst.notes]
    pitch_range = (
        f"{pretty_midi.note_number_to_name(min(pitches))} - {pretty_midi.note_number_to_name(max(pitches))}"
        if pitches
        else "N/A"
    )

    audio_info = _render_audio_files(
        pm=pm,
        midi_path=midi_path,
        wav_path=OUTPUT_DIR / f"{base_name}.wav",
        mp3_path=OUTPUT_DIR / f"{base_name}.mp3",
        genre=genre,
    )

    # Remove intermediate MIDI artifact after audio rendering so only playable audio remains.
    midi_path.unlink(missing_ok=True)

    result = {
        "id": base_name,
        "audio_filename": audio_info["audio_filename"],
        "audio_format": audio_info["audio_format"],
        "audio_url": audio_info["audio_url"],
        "download_url": audio_info["download_url"],
        "wav_filename": audio_info["wav_filename"],
        "mp3_filename": audio_info["mp3_filename"],
        "audio_available": audio_info["audio_available"],
        "mp3_available": audio_info["mp3_available"],
        "audio_renderer": audio_info["audio_renderer"],
        "audio_message": audio_info["audio_message"],
        "genre": genre,
        "mood": mood,
        "duration_seconds": round(float(pm.get_end_time()), 2),
        "generated_tokens_count": len(generated_tokens),
        "pitch_range": pitch_range,
        "tempo_bpm": tempo_bpm,
        "backend": backend,
        "preview_tokens": generated_tokens[:14],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (OUTPUT_DIR / f"{base_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def list_history() -> List[Dict[str, object]]:
    items: List[Dict[str, object]] = []
    for meta_file in sorted(OUTPUT_DIR.glob("*.json"), reverse=True):
        try:
            item = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        wav_ok = bool(item.get("wav_filename") and (OUTPUT_DIR / str(item["wav_filename"])).exists())
        mp3_ok = bool(item.get("mp3_filename") and (OUTPUT_DIR / str(item["mp3_filename"])).exists())
        if not (wav_ok or mp3_ok):
            continue
        playable = str(item["mp3_filename"]) if mp3_ok else str(item["wav_filename"])
        item["audio_available"] = True
        item["mp3_available"] = mp3_ok
        item["audio_filename"] = playable
        item["audio_format"] = "MP3" if mp3_ok else "WAV"
        item["audio_url"] = f"/api/audio/{playable}"
        item["download_url"] = f"/api/download/audio/{playable}"
        if not wav_ok:
            item["wav_filename"] = None
        if not mp3_ok:
            item["mp3_filename"] = None
        items.append(item)
    items.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
    return items


def _resolve_output_file(filename: str) -> Path:
    candidate = (OUTPUT_DIR / filename).resolve()
    if OUTPUT_DIR.resolve() not in candidate.parents:
        raise ValueError("Invalid filename.")
    return candidate


# ---------------------------------------------------------------------------
# Flask Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(
        {
            "model": get_model_status(),
            "job": _get_job(),
            "audio": check_audio_status(),
            "history": list_history(),
        }
    )


@app.route("/api/generate", methods=["POST"])
def api_generate():
    with _job_lock:
        if _job_state["running"]:
            return jsonify({"error": "Music generation is already running."}), 409

    payload = request.get_json(silent=True) or {}
    genre = str(payload.get("genre", "classical")).strip().lower()
    mood = str(payload.get("mood", "relaxing")).strip().lower()
    try:
        duration_seconds = int(payload.get("duration", 30))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid duration value."}), 400

    if genre not in SUPPORTED_GENRES:
        return jsonify({"error": f"Unsupported genre '{genre}'."}), 400
    if mood not in SUPPORTED_MOODS:
        return jsonify({"error": f"Unsupported mood '{mood}'."}), 400
    if duration_seconds < 10 or duration_seconds > 120:
        return jsonify({"error": "Duration must be between 10 and 120 seconds."}), 400

    _update_job(
        {
            "running": True,
            "stage": "checking_model",
            "message": "Checking trained LSTM model...",
            "epoch": 0,
            "total_epochs": 0,
            "loss": None,
            "accuracy": None,
            "progress_percent": 5,
            "error": None,
        }
    )

    def _worker() -> None:
        try:
            result = run_automatic_generation(
                genre=genre,
                mood=mood,
                duration_seconds=duration_seconds,
                progress_callback=_update_job,
            )
            _update_job(
                {
                    "running": False,
                    "stage": "completed",
                    "message": f"Generated {result['audio_filename']} successfully!",
                    "progress_percent": 100,
                    "latest_result": result,
                }
            )
        except Exception as exc:
            _update_job(
                {
                    "running": False,
                    "stage": "failed",
                    "message": f"Generation failed: {exc}",
                    "error": str(exc),
                    "progress_percent": 0,
                }
            )

    threading.Thread(target=_worker, daemon=True).start()
    return jsonify({"started": True, "job": _get_job()}), 202


@app.route("/api/job/status", methods=["GET"])
def api_job_status():
    return jsonify({"job": _get_job(), "model": get_model_status(), "history": list_history()})


@app.route("/api/download/audio/<path:filename>", methods=["GET"])
def api_download_audio(filename: str):
    """Download the generated playable audio file (WAV or MP3)."""
    try:
        target = _resolve_output_file(filename)
    except ValueError:
        return jsonify({"error": "Invalid filename."}), 400
    ext = target.suffix.lower()
    if not target.exists() or ext not in {".wav", ".mp3"}:
        return jsonify({"error": "Audio file not found."}), 404
    mime = "audio/mpeg" if ext == ".mp3" else "audio/wav"
    return send_file(str(target), as_attachment=True, download_name=target.name, mimetype=mime)


@app.route("/api/audio/<path:filename>", methods=["GET"])
def api_audio(filename: str):
    """Stream the generated WAV or MP3 audio file for direct browser playback."""
    try:
        target = _resolve_output_file(filename)
    except ValueError:
        return jsonify({"error": "Invalid filename."}), 400
    ext = target.suffix.lower()
    if not target.exists() or ext not in {".wav", ".mp3"}:
        return jsonify({"error": "Audio file not found."}), 404
    return send_file(str(target), mimetype="audio/mpeg" if ext == ".mp3" else "audio/wav")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
