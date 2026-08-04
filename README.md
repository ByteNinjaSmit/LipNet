# LipNet — Lip Reading with Deep Learning

A TensorFlow/Keras implementation of **LipNet**, an end-to-end deep learning model that reads lips from silent video and predicts the spoken sentence. The project includes the training notebook, a saved model, and a Streamlit web app (**LipBuddy**) for interactive inference.

Based on the original LipNet architecture ([Assael et al., 2016](https://arxiv.org/abs/1611.01599)) and adapted from [nicknochnack/LipNet](https://github.com/nicknochnack/LipNet.git).

## Demo

The Streamlit app lets you pick a sample video, see the mouth-region frames the model actually processes (as a GIF), and view the model's predicted sentence, decoded from raw CTC tokens to text.

## How It Works

1. **Video preprocessing** — Each `.mpg` clip is read frame-by-frame with OpenCV, converted to grayscale, and cropped to the mouth region (`frame[190:236, 80:220]`). Frames are stacked and normalized (zero mean, unit variance) across the whole clip.
2. **Model architecture** — A 3D-CNN + Bi-LSTM network:
   - 3× `Conv3D` + `ReLU` + `MaxPool3D` blocks (128 → 256 → 75 filters) for spatiotemporal feature extraction
   - `TimeDistributed(Flatten())` to collapse spatial dims per frame
   - 2× `Bidirectional LSTM` (128 units each) with dropout for sequence modeling
   - `Dense(41, softmax)` output layer, one class per character in the vocabulary (a–z, digits, apostrophe, punctuation, space) plus CTC blank
3. **Decoding** — Predictions are decoded from per-frame character probabilities into text using CTC greedy decoding (`tf.keras.backend.ctc_decode`).
4. **Training data** — [GRID corpus](https://spandh.dcs.shef.ac.uk/gridcorpus/) speaker `s1`: `.mpg` video clips paired with `.align` word-alignment files.

## Project Structure

```
LipNet/
├── app/
│   ├── streamlitapp.py       # Streamlit web app (LipBuddy)
│   ├── modelutil.py          # Model architecture + checkpoint loading
│   ├── utils.py               # Video/alignment loading, vocab, preprocessing
│   ├── convert_checkpoint.py # Converts TF checkpoint -> .keras model file
│   └── test_video.mp4        # Sample converted video (generated at runtime)
├── data/
│   ├── s1/                   # GRID corpus video clips (.mpg) for speaker s1
│   └── alignments/s1/        # Word-level alignment files (.align)
├── models/
│   ├── checkpoint*            # TensorFlow training checkpoint (weights)
│   ├── lipnet_model.keras     # Converted Keras 3 model
│   └── lipnet_model_fixed.keras
├── LipNet.ipynb               # Full training notebook (data pipeline, model, training, inference)
├── requirements.txt           # Python dependencies
├── data.zip / checkpoints.zip # Archived copies of data/checkpoints
└── models - checkpoint *.zip  # Archived model checkpoints at different epochs
```

## Setup

### Prerequisites
- Python 3.10
- [FFmpeg](https://ffmpeg.org/download.html) on your `PATH` (used by the app to transcode `.mpg` clips to `.mp4` for browser playback)

### Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

> Note: a pre-built virtual environment (`lip/`) is checked into this repo. You don't need it — create your own venv as above instead of relying on the committed one.

### Data

Sample GRID corpus clips and alignments are already included under `data/s1` and `data/alignments/s1` (also archived as `data.zip`). To add more speakers, follow the same folder structure: `data/<speaker>/*.mpg` and `data/alignments/<speaker>/*.align`.

## Usage

### Run the web app

```bash
cd app
streamlit run streamlitapp.py
```

Then open the local URL Streamlit prints (default `http://localhost:8501`). Select a video from the sidebar dropdown to see the playback, the model's input frames, and the predicted text.

### Train / experiment in the notebook

Open `LipNet.ipynb` to walk through the full pipeline:
1. Data loading functions (video + alignment parsing)
2. `tf.data` pipeline construction (batching, padding)
3. Model architecture definition
4. Training loop with a custom CTC loss and learning-rate schedule
5. Inference and evaluation on test clips

### Convert a checkpoint to `.keras` format

If you've trained new weights and only have a TensorFlow checkpoint (`models/checkpoint*`), convert it to a standalone Keras 3 model file:

```bash
cd app
python convert_checkpoint.py
```

This produces `models/lipnet_model.keras`.

## Model I/O

| | Shape | Notes |
|---|---|---|
| Input | `(75, 46, 140, 1)` | 75 frames, 46×140 grayscale mouth crop |
| Output | `(75, 41)` | Per-frame softmax over 41-character vocabulary |

Vocabulary: `a-z`, `'`, `?`, `!`, `1-9`, and space, mapped via `tf.keras.layers.StringLookup`.

## Acknowledgements

- Original LipNet paper: Assael, Y. M., Shillingford, B., Whiteson, S., & de Freitas, N. (2016). *LipNet: End-to-End Sentence-level Lipreading*.
- Reference implementation: [nicknochnack/LipNet](https://github.com/nicknochnack/LipNet.git)
- Training data: [GRID audiovisual sentence corpus](https://spandh.dcs.shef.ac.uk/gridcorpus/)
