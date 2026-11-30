# CodeAlpha Music Generation AI (Artificial Intelligence Internship – Task 3)

An AI-powered music generation web application developed using **Python Flask**, **TensorFlow/Keras LSTM**, **Music21**, **PrettyMIDI**, and **NumPy**. The application generates original musical sequences based on the user's selected genre, mood, and duration, allowing users to listen to and download generated music directly through the browser.

## Features

- **AI Music Generation:** Generates original musical sequences using an LSTM-based deep learning model.
- **Multiple Music Genres:** Supports Classical, Jazz, Piano, Electronic, and Ambient styles.
- **Mood Selection:** Allows users to customize the musical mood.
- **Duration Control:** Generates music according to the selected playback duration.
- **Automatic Model Training:** Trains the LSTM model automatically when music is generated for the first time.
- **Model Reusability:** Saves trained model weights for reuse in future music generation requests.
- **Direct Audio Playback:** Allows users to listen to generated music directly in the browser without manually handling MIDI files.
- **Audio Download:** Provides generated music as downloadable WAV audio.
- **MP3 Support:** Supports MP3 rendering through optional FluidSynth, SoundFont, TiMidity++, and FFmpeg installations.
- **Musical Sequence Generation:** Uses predicted notes and chords to create new musical compositions.
- **Audio Synthesis:** Uses PrettyMIDI and harmonic audio synthesis to render playable audio at 44.1 kHz.

## Technologies Used

- **Backend:** Python, Flask
- **Deep Learning:** TensorFlow, Keras, LSTM
- **Music Processing:** Music21, PrettyMIDI
- **Numerical Computing:** NumPy
- **Audio Processing:** WAV, FluidSynth, TiMidity++, FFmpeg
- **Frontend:** HTML5, CSS3, JavaScript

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

## How AI Music Generation Works

1. **Musical Training Sequences:** Creates built-in musical note and chord sequences using different styles, including Classical, Jazz, Piano, Electronic, and Ambient.
2. **LSTM Model Training:** Uses TensorFlow/Keras to train a Long Short-Term Memory (LSTM) model on musical sequences.
3. **Automatic Model Loading:** Checks whether a previously trained model is available and reuses its saved weights when possible.
4. **Music Sequence Prediction:** Predicts new musical notes and chords based on learned patterns.
5. **Audio Rendering:** Converts generated musical sequences into playable audio using PrettyMIDI and harmonic audio synthesis.
6. **Music Playback:** Sends the generated audio to the browser for direct playback and downloading.

## Run in
