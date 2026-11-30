# CodeAlpha_MusicGenerationAI

A direct **AI Music Generation** web application built for **CodeAlpha Artificial Intelligence Internship — Task 3** using **Python**, **Flask**, **TensorFlow / Keras LSTM**, **Music21**, **PrettyMIDI**, and **NumPy**.

Users simply select **Genre**, **Mood**, and **Duration**, then click **Generate Music** to listen and download playable audio directly in the browser — with zero MIDI uploads or downloads.

---

## Project Structure

```text
CodeAlpha_MusicGenerationAI/
├── app.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

---

## How Direct Music Generation Works

1. **Built-in Training Sequences:** `app.py` builds musical note and chord sequences across **Classical** (public-domain Bach chorales via `music21.corpus` + classical motifs), **Jazz**, **Piano**, **Electronic**, and **Ambient** styles.
2. **Automatic LSTM Training:** On the first **Generate Music** click, `app.py` checks whether a trained LSTM model is saved in the runtime directory (`%TEMP%/codealpha_musicgen_runtime`). If not, it automatically trains the LSTM model and reuses those saved weights on future requests.
3. **Original Sequence Generation & Audio Rendering:** The LSTM predicts a new sequence tailored to the selected genre, mood, and duration, renders it with **PrettyMIDI** + genre-voiced harmonic audio synthesis into a `44.1 kHz` **WAV** file (or **FluidSynth + `.sf2` SoundFont** / **TiMidity++** + **FFmpeg** for **MP3** when installed), and returns `audio_url` and `download_url` to the browser player.

---

## Running Instructions

```powershell
py -m pip install -r requirements.txt
py app.py
```

*(If `py` is not registered on your system, run `python -m pip install -r requirements.txt` and `python app.py`.)*

Open in your browser:

```text
http://127.0.0.1:5000
```
