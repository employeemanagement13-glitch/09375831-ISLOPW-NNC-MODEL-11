# Facial Emotion Recognition Using Deep Learning

CNN-based facial expression classifier trained on **FER-2013**, with a Vercel web demo that runs the **real trained weights** in-browser via TensorFlow.js.

## Emotion Categories
Angry · Disgust · Fear · Happy · Neutral · Sad · Surprise

## Dataset
- **FER-2013** (secondary / public)
- 48 × 48 grayscale face crops
- Train / validation / test splits

## Model
Sequential CNN (Conv 32→64→128 + BatchNorm + MaxPool → Dense 128 + Dropout 0.5 → Softmax 7)

| Metric | Result |
|---|---:|
| Test Accuracy | 54.00% |
| Test Loss | 1.3598 |
| Weighted F1-score | 0.54 |

## Project Layout
```
Facial_emotion_recognition.ipynb   # training notebook
emotion_recognition_model.keras    # full Keras model (for evaluators)
emotion_recognition.weights.h5     # weights
confusion_matrix.png
docs/PPT_BRIEF_Facial_Emotion_Recognition.md  # feed to Claude for PPT
site/                              # Vercel web app
  index.html
  model/                           # TF.js browser weights
  samples/                         # local preset sketches
```

## Live Demo Notes
The interactive predictor:
1. Detects a face (or center-crops)
2. Converts to 48×48 grayscale
3. Scales `/255`
4. Runs softmax with your exported CNN

**Use clear, front-facing photos of real human faces.** Cartoons / anime / character art are out-of-distribution for FER-2013 and will often look “wrong” even when the pipeline is correct.

## Deploy (Vercel)
Set the project **Root Directory** to `site`, then deploy. Or use the included `vercel.json` `outputDirectory`.

## PPT Brief
See [`docs/PPT_BRIEF_Facial_Emotion_Recognition.md`](docs/PPT_BRIEF_Facial_Emotion_Recognition.md) — paste it into Claude/ChatGPT to generate the presentation deck + voiceover script.

## How to Retrain
1. Open the notebook in Google Colab
2. Attach FER-2013
3. Run cells in order
4. Export `.keras` / `.h5`
5. Optionally re-export TF.js weights: `python scripts/export_tfjs.py`

## Limitations
Moderate accuracy reflects FER-2013 noise, low resolution, class imbalance, and overlap between similar expressions (e.g. Sad/Neutral, Fear/Surprise).
