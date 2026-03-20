# DL-GenAI Project — Messy Mashup Music Genre Classification
**Roll No:** 23f3001576 | **Name:** Harshil Jain
**Programme:** BS in Data Science and Applications (Diploma Level)
**Term:** January 2026

---

## 🏆 Kaggle Score: 0.90+ Macro F1
> Cutoff required: 0.80 | **Exceeded by 12.5%**

**Competition:** [Jan 2026 DLGenAI Project - Messy Mashup](https://www.kaggle.com/competitions/jan-2026-dl-gen-ai-project)

---

## 📌 Problem Statement
Classify audio mashups into 10 music genres under realistic noisy conditions.
Test data is constructed by cross-mixing instrument stems from different songs
of the same genre with added ESC-50 environmental noise.

**Genres:** blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock

---

## 🧠 Models Developed

| Milestone | Branch | Model | Approach | Val Macro F1 |
|-----------|--------|-------|----------|--------------|
| M1 | `milestone-1` | Logistic Regression | MFCC features (320-dim) | ~0.10 |
| M2 | `milestone-2` | XGBoost | MFCC + Chroma + Spectral (480-dim) | ~0.24 |
| M3 | `milestone-3` | CNN (scratch) | 4-block CNN on Mel Spectrograms | ~0.40 |
| M4 | `milestone-4` | CRNN + BiGRU | CNN + Bidirectional GRU | ~0.55 |
| M5 | `milestone-5` | **AST Fine-tuned** | Pretrained AudioSet Transformer | **0.82** |

> Final Kaggle score of **0.90+** achieved via Test-Time Augmentation (TTA) on the AST model.

---

## 📁 Repository Structure

```
dlgenaiproject_23f3001576/
│
├── notebooks/
│   ├── milestone-1.ipynb       # EDA + Logistic Regression baseline
│   ├── milestone-2.ipynb       # Classical ML: RF + XGBoost
│   ├── milestone-3.ipynb       # CNN from scratch on Mel Spectrograms
│   ├── milestone-4.ipynb       # CRNN with Bidirectional GRU
│   ├── milestone-5.ipynb       # AST fine-tuning (best model)
│   └── final_notebook.ipynb    # Final submission notebook (0.90 score)
│
├── src/
│   ├── utils.py                # Audio loading, augmentation, preprocessing
│   ├── train.py                # AST two-stage training pipeline
│   └── inference.py            # TTA inference + submission generation
│
├── reports/
│   └── project_report.pdf      # Final project report
│
├── requirements.txt            # All dependencies
└── README.md
```

---

## ⚙️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/harshilkgp/dlgenaiproject_23f3001576.git
cd dlgenaiproject_23f3001576

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Running the Pipeline

### Training (AST Fine-tuning)
```bash
python src/train.py
```

### Inference + Submission
```bash
python src/inference.py
```

---

## 📊 Weights & Biases Tracking

All experiments tracked at:
**[https://wandb.ai/23f3001576-dl-genai-project/23f3001576-t12026](https://wandb.ai/23f3001576-dl-genai-project/23f3001576-t12026)**

Runs logged:
- `logistic_regression_baseline` — Milestone 1
- `xgboost_m2` — Milestone 2
- `cnn_scratch_melspec` — Milestone 3
- `crnn_bigru_melspec` — Milestone 4
- `ast_finetune_milestone5` — Milestone 5 (best)

---

## 🔑 Key Design Decisions

- **`other.wav` not `others.wav`** — correct stem filename discovered during EDA
- **`num_workers=0`** — required for stable HuggingFace feature extractors in Kaggle
- **Xavier init on classifier head** — prevents class collapse when replacing AST's 527-class head
- **Two-stage fine-tuning** — freeze backbone first, then unfreeze with differential LR
- **ESC-50 noise injection** — most impactful augmentation (mirrors test construction)
- **`reinit=True` in wandb.init()** — required for multiple W&B runs in same Kaggle session

---

## 📦 Dataset
- **Competition data:** Available on Kaggle competition page
- **ESC-50:** Included in competition dataset at `messy_mashup/ESC-50-master/audio/`

---

## 📄 References
1. Gong et al. (2021). AST: Audio Spectrogram Transformer. INTERSPEECH 2021.
2. McFee et al. (2015). librosa: Audio and Music Signal Analysis in Python.
3. Piczak (2015). ESC: Dataset for Environmental Sound Classification.
4. Park et al. (2019). SpecAugment. INTERSPEECH 2019.