# Facial Emotion Recognition Using Deep Learning — Presentation Brief

> **Purpose of this file:** Feed this document to Claude / ChatGPT to generate a complete PowerPoint deck (≈10–14 slides) with speaker notes. Keep slide text short; put detail in notes.

---

## Slide Deck Instructions for the AI Generator

1. Create a **professional academic** presentation (not overly flashy).
2. Suggested visual theme: **white background + deep red accents** (#C92A2A / #86181D), clean sans-serif titles.
3. Include **speaker notes** under every slide (2–4 sentences) suitable for voiceover recording.
4. Target length: **12 slides**.
5. Include one slide that honestly covers **limitations** and **why cartoon images fail**.
6. Do **not** invent metrics beyond those listed here.
7. Leave placeholder URLs where marked `YOUR_*` so the student can paste real links.

---

## Project Identity

| Field | Value |
|---|---|
| Project title | Facial Emotion Recognition Using Deep Learning |
| Short brand name | EmotionAI |
| Course | Deep Learning Semester Project |
| Task type | Multi-class image classification |
| Dataset | FER-2013 (secondary / public benchmark) |
| Framework | TensorFlow 2.x / Keras |
| Input | 48 × 48 grayscale face crop |
| Classes (7) | Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise |
| Model file | `emotion_recognition_model.keras` |
| Weights file | `emotion_recognition.weights.h5` |
| Notebook | `Facial_emotion_recognition.ipynb` |
| Web demo | Vercel static app with **TensorFlow.js** in-browser inference |
| Test accuracy | **54.00%** |
| Test loss | **1.3598** |
| Weighted F1 | **0.54** |

---

## Suggested Slide Outline

### Slide 1 — Title
- **Title:** Facial Emotion Recognition Using Deep Learning
- **Subtitle:** CNN on FER-2013 · TensorFlow / Keras · Vercel Live Demo
- **Footer:** Deep Learning Semester Project · 2026
- **Speaker notes:** Introduce yourself, the course, and that the project covers dataset → training → weights → GitHub → Vercel demo → report → LinkedIn.

### Slide 2 — Problem Statement & Motivation
- Humans convey emotion through facial expression; machines need reliable perception for HCI, accessibility, education analytics, and affective computing.
- Goal: classify a face image into one of **7 emotion categories**.
- Approach: custom **Convolutional Neural Network** trained on FER-2013.
- **Speaker notes:** Emphasize why CNNs fit spatial facial patterns better than classical ML on raw pixels.

### Slide 3 — Project Scope & Deliverables
Cover the required workflow:
1. Dataset collection (FER-2013)
2. Model training & saved weights
3. Public GitHub repository (code + weights + dataset link)
4. Vercel web deployment (dataset/code details, live predictions, report + GitHub links)
5. AI-assisted project report/article
6. PPT + voiceover video (YouTube)
7. LinkedIn project post
- **Speaker notes:** Mention automated evaluation crawler expects live links and downloadable weights.

### Slide 4 — Dataset: FER-2013
- Source: public FER-2013 benchmark (Kaggle / academic distribution)
- Image size: **48 × 48**, **grayscale**
- Splits: train / validation / test via folder structure
- Class counts (approx.): Angry 4953 · Disgust 547 · Fear 5121 · Happy 8989 · Neutral 6198 · Sad 6077 · Surprise 4002
- Key issue: **class imbalance** (Happy large; Disgust rare)
- **Speaker notes:** Explain that low resolution + label noise make FER-2013 famously hard; ~60–70% is already strong for many papers without heavy augmentation/transfer learning.

### Slide 5 — Data Pipeline
- `image_dataset_from_directory` with `color_mode='grayscale'`, `image_size=(48,48)`, `label_mode='int'`
- Class order (alphabetical folders): `['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']`
- Rescaling: `Rescaling(1./255)` inside the model
- **Speaker notes:** Matching this exact preprocessing at inference time is critical for correct predictions.

### Slide 6 — Model Architecture
Sequential CNN:
1. Input `(48, 48, 1)` + Rescaling
2. Conv2D 32 → BatchNorm → MaxPool
3. Conv2D 64 → BatchNorm → MaxPool
4. Conv2D 128 → BatchNorm → MaxPool
5. Flatten → Dense 128 → Dropout 0.5
6. Dense 7 Softmax
- Compile: **Adam**, loss **sparse_categorical_crossentropy**, metric **accuracy**
- Regularization: Dropout 0.5 + Batch Normalization
- **Speaker notes:** Walk layer-by-layer; note parameter concentration in the dense head after flatten (6×6×128 → 4608 features).

### Slide 7 — Training Setup
- Framework: TensorFlow / Keras (Google Colab)
- Optimizer: Adam (learning rate schedule used during continued training)
- Checkpointing: best validation model saved (e.g. `best_emotion_model.keras`)
- Final exports:
  - `emotion_recognition_model.keras`
  - `emotion_recognition.weights.h5`
- **Speaker notes:** Mention two-phase / continued training if asked; keep numbers honest.

### Slide 8 — Results & Metrics
| Metric | Value |
|---|---:|
| Test Accuracy | 54.00% |
| Test Loss | 1.3598 |
| Weighted F1-score | 0.54 |

- Best class: **Happy** (most distinctive mouth cues; more samples)
- Harder classes: **Disgust**, **Fear**, **Sad** (overlap + imbalance)
- Show confusion-matrix insights: Happy & Surprise diagonals stronger; Sad often confused with Neutral/Fear
- **Speaker notes:** Contextualize 54% against FER-2013 difficulty; do not claim SOTA.

### Slide 9 — Live Demo & Inference Pipeline (important)
Web app runs **real** browser inference with TensorFlow.js:
1. Upload / preset image
2. Detect face (TinyFaceDetector) or fall back to center crop
3. Convert crop → **48×48 grayscale**
4. Scale pixels `/255`
5. Softmax probabilities for 7 classes
- Artifacts for crawlers: Keras model + H5 weights in GitHub
- **Speaker notes:** Call out the previous bug: the old UI used **random fake scores** on upload. That is fixed. Also warn that cartoons/anime are out-of-distribution.

### Slide 10 — Why Predictions Can Look “Wrong”
Root causes (use as bullets):
1. **Domain shift:** FER-2013 = real human face crops, not cartoons/characters/emojis
2. **Resolution:** 48×48 discards fine detail
3. **Label noise & ambiguity** in FER-2013
4. **Class confusion:** Fear↔Surprise, Sad↔Neutral
5. **Input framing:** if no face is detected, center-crop may include background/hair/hands
6. **Model capacity / accuracy ceiling** ~54% on test set
- **Speaker notes:** This slide builds credibility. Recommend demos with clear, front-facing photos.

### Slide 11 — Web Deployment & Repository Structure
- GitHub: source, notebook, weights, confusion matrix, README, dataset link
- Vercel: red/white UI showcasing dataset, architecture, metrics, live predictor, report & GitHub links
- Report PDF linked from the site
- LinkedIn post with all project links
- Placeholders to fill:
  - `YOUR_GITHUB_URL`
  - `YOUR_VERCEL_URL`
  - `YOUR_YOUTUBE_URL`
  - `YOUR_LINKEDIN_POST_URL`
  - `YOUR_REPORT_URL` (Medium / Drive / PDF)
- **Speaker notes:** Stress that evaluation crawler needs public, unbroken links.

### Slide 12 — Conclusion & Future Work
- Delivered end-to-end DL pipeline: data → CNN → evaluation → deployable demo
- Demonstrates practical skills in preprocessing, CNN design, training, and web ML deployment
- Future improvements:
  - Transfer learning (MobileNetV2 / ResNet)
  - Stronger augmentation & class-balanced sampling
  - Facial landmark alignment
  - Higher-resolution datasets / modern FER benchmarks
- Thank you / Q&A
- **Speaker notes:** End with reflection on what was learned and invite questions.

---

## Optional Extra Slides (if needed)

### A — Technologies Used
Python, TensorFlow/Keras, NumPy, Scikit-learn, Matplotlib, Pillow, Google Colab, TensorFlow.js, face-api.js (face crop), Tailwind CSS, Chart.js, Vercel

### B — Ethics & Responsible Use
Emotion recognition can be wrong; avoid high-stakes decisions (hiring, policing). Obtain consent for camera demos. Dataset bias exists across demographics.

---

## Voiceover Script Skeleton (≈7–9 minutes)

1. **0:00–0:40** Title + motivation  
2. **0:40–1:30** Problem & 7 classes  
3. **1:30–2:40** FER-2013 dataset + imbalance  
4. **2:40–4:00** CNN architecture walkthrough  
5. **4:00–5:10** Training + metrics (54%, F1 0.54)  
6. **5:10–6:30** Live demo explanation + why cartoons fail  
7. **6:30–7:30** Repo / Vercel / report / LinkedIn links  
8. **7:30–8:30** Limitations, future work, thank you  

---

## One-Paragraph Project Summary (for LinkedIn / abstract)

This project implements a Convolutional Neural Network in TensorFlow/Keras to classify facial expressions into seven emotions using the FER-2013 benchmark dataset (48×48 grayscale images). The trained model and weights are published in a public GitHub repository, documented in an AI-assisted technical report, and demonstrated through a Vercel web application that runs real in-browser inference with TensorFlow.js after face-aware preprocessing. On the held-out test set the model reaches 54.00% accuracy and a weighted F1-score of 0.54, with strongest performance on Happy expressions and known confusion among visually similar classes such as Sad/Neutral and Fear/Surprise.

---

## Accurate Q&A Cheat Sheet

**Q: Why only ~54% accuracy?**  
A: FER-2013 is noisy, low-resolution, and imbalanced; many published CNNs without heavy transfer learning land in a similar range.

**Q: Why did my cartoon image fail?**  
A: The model never saw cartoons during training. Features of anime/characters differ sharply from real FER faces.

**Q: Does the website use the real model?**  
A: Yes — TensorFlow.js loads exported weights from `site/model/` and runs softmax inference after 48×48 grayscale preprocessing.

**Q: What loss was used?**  
A: `sparse_categorical_crossentropy` because labels are integer class indices.

**Q: Class order?**  
A: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise (directory alphabetical order).

---

## File Map for the Repo (mention on a slide if useful)

```
/
├── Facial_emotion_recognition.ipynb
├── emotion_recognition_model.keras
├── emotion_recognition.weights.h5
├── confusion_matrix.png
├── requirement.txt
├── README.md
├── docs/
│   ├── Facial_Emotion_Recognition_Report.pdf
│   ├── Facial_Emotion_Recognition_Presentation.pptx
│   └── PPT_BRIEF_Facial_Emotion_Recognition.md  ← this file
└── site/
    ├── index.html          (Vercel UI + live demo)
    ├── model/              (TF.js weights for browser inference)
    ├── confusion_matrix.png
    └── Facial_Emotion_Recognition_Report.pdf
```

---

## Prompt You Can Paste Into Claude for PPT Generation

```
Using the markdown brief below, generate a complete 12-slide PowerPoint outline
with slide titles, bullet text, and speaker notes. Use a white + deep-red academic
visual style. Keep bullets concise. Do not invent metrics. After the outline,
also provide a short voiceover script (~8 minutes) aligned to the slides.

[Paste this entire PPT_BRIEF file]
```
