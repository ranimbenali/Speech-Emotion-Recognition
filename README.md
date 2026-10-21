# 🎙️ Speech Emotion Recognition & Enhancement

## Project Overview

This project aims to **recognize emotions from speech** and **enhance the emotional clarity of speech data** using deep learning.
High-quality emotional speech datasets are rare, so the project combines:

- a **ResNet-50 emotion classifier** trained on mel-spectrograms
- a **conditional diffusion model (DDPM)** that generates **emotionally enhanced** mel-spectrograms, guided by emotion embeddings

**Use cases:** call centers, virtual assistants, healthcare applications, data augmentation and expressive speech synthesis.

---

## ⚙️ Pipeline

### 1. Data Preparation
- Resampling audio to a common sample rate
- Fixed length of **10 seconds** (padding / truncation)
- **STFT** (window 1024, hop 256) → **80-band mel-spectrograms**
- **Z-score normalization**
- Custom PyTorch `EmotionalSpeechDataset`

### 2. Emotion Recognition Model
- **ResNet-50** backbone, first conv layer adapted to **single-channel** mel-spectrograms
- **256-dimensional emotion embedding** + classification head
- Adam optimizer (lr = 1e-4), CrossEntropyLoss

### 3. Diffusion Model
- U-Net style architecture with **ResNet blocks**, **time embeddings** and **attention**
- **Conditioned on emotion embeddings** from the frozen emotion model
- Linear beta schedule, forward noising (`q_sample`) and MSE noise-prediction loss
- Memory optimizations: sub-batching, **mixed precision**, cache clearing

### 4. Evaluation
- Loss and accuracy curves
- **Original vs. enhanced** mel-spectrogram comparison, with audio playback

---

## 📊 Visualizations

- Mel-spectrograms and waveforms per emotion
- Side-by-side comparison of original and enhanced emotional speech

---

## 🔧 Tech Stack

Python · PyTorch · Torchaudio · Librosa · NumPy · Matplotlib · Kaggle (GPU)

---

## 🚀 How to Run

1. Open `Deep_learning_Project.ipynb` in **Kaggle** or **Google Colab** (GPU recommended)
2. Run the first cells to log in to Kaggle and download the datasets
3. Run the notebook cells in order: data preparation → emotion model training → diffusion training → evaluation

---

## 📁 Project Structure

```
Speech-Emotion-Recognition/
└── Deep_learning_Project.ipynb   # Full pipeline: data, models, training, evaluation
```

---

## 👩‍💻 Author

**Ranim Benali** — [GitHub](https://github.com/ranimbenali) · [LinkedIn](https://www.linkedin.com/in/benaliranim/)
