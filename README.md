# CodeAlpha_EmotionRecognition

> **CodeAlpha ML Internship — Task 2: Emotion Recognition from Speech**

## 📌 Objective
Recognize human emotions (happy, sad, angry, fearful, neutral, disgust, surprised) from speech audio using MFCC features and machine learning classifiers.

## 🧠 Approach
- Extract **MFCC (Mel-Frequency Cepstral Coefficients)** features — 40 means + 40 standard deviations per sample
- Additional acoustic features: energy, zero-crossing rate, tempo
- Train and compare multiple classifiers

## 🤖 Models Used
| Model | Description |
|-------|-------------|
| SVM (RBF Kernel) | Effective in high-dimensional MFCC feature space |
| Random Forest | Ensemble, robust to noise |
| Gradient Boosting | Strong sequential learner |

## 📊 Features Extracted
| Feature | Description |
|---------|-------------|
| MFCC Means (×40) | Mean of each MFCC coefficient |
| MFCC Stds (×40) | Std deviation of each coefficient |
| Energy | Overall loudness of utterance |
| Zero Crossing Rate | How often signal crosses zero (pitch proxy) |
| Tempo | Speech rate |

## 🗂️ Dataset
Simulated MFCC feature dataset (840 samples × 83 features) based on RAVDESS/TESS/EMO-DB patterns.

**To use real RAVDESS dataset:**
```python
import librosa
y, sr = librosa.load('audio.wav')
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
```

## 🚀 How to Run
```bash
pip install scikit-learn pandas numpy matplotlib seaborn librosa
python emotion_recognition.py
```

## 📁 Files
```
├── emotion_recognition.py    # Main script
├── emotion_features.csv      # MFCC feature dataset
├── emotion_results.png       # Confusion matrices
├── model_comparison.png      # Accuracy comparison
└── README.md
```

---
*CodeAlpha Machine Learning Internship*
