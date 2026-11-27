```markdown
# SMS Spam Detection using Ensemble ML & DistilBERT

This repository contains an end-to-end SMS Spam Detection pipeline that combines traditional Machine Learning models (via an Ensemble architecture) with State-of-the-Art Deep Learning (DistilBERT) to achieve reliable, high-confidence classification of spam messages.

## 🚀 Project Overview

Identifying spam in text messages is a critical challenge. While traditional models are extremely fast and light, deep-learning models capture subtle semantic context. This project integrates **both** paradigms:
1. **Traditional Machine Learning Ensemble** (with TF-IDF and Random Oversampling):
   - Naive Bayes
   - Logistic Regression
   - Random Forest
   - XGBoost
2. **Deep Learning (DistilBERT)**:
   - Fine-tuned `distilbert-base-uncased` transformer model.
3. **Unified Predictor (Meta-Ensemble)**:
   - Computes a blended probability score combining ML Ensemble & DistilBERT to provide a highly accurate **Risk Assessment** for incoming messages.

---

## 📊 Model Performance Results

### Traditional ML & Ensemble Models
All models were evaluated using TF-IDF representation on balanced training data (oversampled with `RandomOverSampler` due to initial class imbalance):

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **98.57%** | **97.16%** | **91.95%** | **94.48%** |
| **Random Forest** | 98.12% | 100.00% | 85.91% | 92.42% |
| **Naive Bayes** | 97.31% | 88.89% | 91.28% | 90.07% |
| **XGBoost** | 97.13% | 90.91% | 87.25% | 89.04% |

### DistilBERT Transformer Model
Fine-tuned over 3 epochs, DistilBERT achieves stellar performance, particularly on minimizing False Positives (100% Precision):
- **Eval Accuracy:** 99.19%
- **Eval F1 Score:** 96.89%
- **Eval Precision:** 100.00%
- **Eval Recall:** 93.96%

---

## 🛠️ Tech Stack & Key Libraries
- **Languages & Runtimes:** Python 3, Jupyter Notebook / Google Colab (GPU-accelerated runtime recommended)
- **Data Manipulation:** `pandas`, `numpy`, `re`
- **Classical ML & Vectorization:** `scikit-learn`, `xgboost`, `imbalanced-learn`
- **NLP Utilities:** `nltk` (Stopwords & Lemmatization)
- **Deep Learning / Transformers:** `transformers` (Hugging Face), `datasets`, `torch` (PyTorch)
- **Model Serialization:** `joblib`

---

## 📂 Folder & Model Export Structure
When running the full training script, the models are saved under `/content/saved_models` and zipped for deployments:
```
saved_models/
├── vectorizer.joblib             # Saved TF-IDF Vectorizer
├── classic_ml_models.joblib       # Dict containing trained NB, LR, RF, & XGB models
└── distilbert_model/             # Saved PyTorch checkpoint weights and tokenizer files
    ├── config.json
    ├── model.safetensors
    ├── tokenizer_config.json
    └── tokenizer.json
```

---

## 🔮 Real-time Unified Inference Example

Our `predict_sms_unified()` system passes inputs through both pipelines simultaneously:

```python
# Example prediction with a suspicious package delivery SMS
predict_sms_unified("Your package is waiting at our shipping hub. Please update your delivery preferences online.")
```

**Output:**
```text
=================== INPUT MESSAGE ===================
Your package is waiting at our shipping hub. Please update your delivery preferences online.
=====================================================

--- ML ENSEMBLE PROBABILITIES ---
Naive Bayes         : 83.03% Spam
Logistic Regression : 57.12% Spam
Random Forest       : 35.34% Spam
XGBoost             : 6.91% Spam
-> Ensemble Mean Score : 45.60% (HAM)

--- DEEP LEARNING (DistilBERT) ---
DistilBERT Spam Score: 45.17% (HAM)

=================== FINAL VERDICT ===================
Combined Spam Score : 45.38%
Verdict             : HAM
Risk Assessment     : 🟡 Low Risk
=====================================================
```

---

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/MrAkash03/SMS-spam-classification.git
   cd sms-spam-detector
   ```
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Colab notebook or export it to a standalone Python script to train your custom models and run inference.
```
