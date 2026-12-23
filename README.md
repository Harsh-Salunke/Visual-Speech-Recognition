# Visual Speech Recognition (LipNet)

An end-to-end deep learning project for **Visual Speech Recognition (Lip-Reading)**. This project leverages a 3D Convolutional Neural Network (Conv3D) combined with Bidirectional Gated Recurrent Units (BiGRU) and Connectionist Temporal Classification (CTC) loss to transcribe speech from silent video clips.

---

## 📊 Final Performance Report

After training for 50 epochs on the GRID Corpus dataset, the model demonstrated significant learning, reducing the Character Error Rate (CER) from a baseline of ~77% to a final **38.24%**.

### Metrics
| Metric | Result |
| :--- | :--- |
| **Character Error Rate (CER)** | **38.24%** |
| **Word Error Rate (WER)** | **71.27%** |
| **Exact Match Accuracy** | **0.00%** |

*Note: While WER remains high due to the sensitivity of word-level matching, the model shows strong capability in capturing the sentence structure and correct phonetic features, evidenced by a 50% improvement in CER over the baseline.*

### Key Learnings
- **Visual Similarity (Visemes)**: The model demonstrates confusion between visually similar words (e.g., `bin` vs `sin`, `place` vs `slac`), which is expected in visual lip-reading tasks.
- **Model Efficiency**: With only ~550k parameters, this "Light" LipNet architecture is highly efficient for Colab-based training.
- **Training Stability**: The model converged smoothly with CTC loss, showing clear improvement over 50 epochs.

---

## 🚀 Getting Started

### Prerequisites
- Google Colab with **T4 GPU** enabled.
- Dataset (GRID Corpus) uploaded to Google Drive at:
  `/MyDrive/data/data/` (containing `s1/` and `alignments/s1/` subfolders).

### Running the Project
1. Open `speech_recognition.py` in Google Colab.
2. Ensure the `DATA_DIR` matches your Drive path.
3. Run **Runtime → Run all**.
4. The best model will automatically save to: `/content/drive/MyDrive/models/best_model.weights.h5`.

---

## 📂 Repository Contents
- `speech_recognition.py`: Complete training and evaluation pipeline.
- `lipnet_eval_results.csv`: Detailed breakdown of test-set predictions and errors.
- `README.md`: This file.
