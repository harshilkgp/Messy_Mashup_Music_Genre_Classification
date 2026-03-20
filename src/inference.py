"""
inference.py — TTA Inference & Kaggle Submission Generation
Roll No: 23f3001576 | Project: Messy Mashup Music Genre Classification

Usage:
    python src/inference.py

Loads the trained production_model.pth and generates submission.csv
using Test-Time Augmentation (TTA) over 5 random audio crops.

Requires:
    - Trained model at /kaggle/working/production_model.pth
    - Competition data at /kaggle/input/jan-2026-dl-gen-ai-project/
"""

import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import ASTFeatureExtractor, ASTForAudioClassification

from utils import (
    GENRES, GENRE_TO_IDX, IDX_TO_GENRE, N_CLASSES,
    SAMPLE_RATE, MAX_LEN,
    build_noise_pool, load_mashup_audio, center_crop,
    random_crop, peak_normalize, add_esc50_noise
)

warnings.filterwarnings('ignore')

# ── Config ───────────────────────────────────────────────────────────────────
DATA_ROOT  = '/kaggle/input/jan-2026-dl-gen-ai-project/messy_mashup'
MASHUP_DIR = os.path.join(DATA_ROOT, 'mashups')
ESC_DIR    = os.path.join(DATA_ROOT, 'ESC-50-master', 'audio')
MODEL_PATH = '/kaggle/working/production_model.pth'
OUTPUT_CSV = '/kaggle/working/submission.csv'
MODEL_NAME = 'MIT/ast-finetuned-audioset-10-10-0.4593'
N_TTA      = 5          # Number of TTA crops — more = better, slower

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')


# ── Model Loading ────────────────────────────────────────────────────────────

def load_model(model_path, model_name=MODEL_NAME):
    """
    Load the fine-tuned AST model from checkpoint.

    Args:
        model_path: Path to saved .pth state dict
        model_name: HuggingFace model identifier

    Returns:
        model in eval mode on DEVICE
    """
    print(f'Loading model from {model_path}...')
    model = ASTForAudioClassification.from_pretrained(
        model_name,
        num_labels              = N_CLASSES,
        id2label                = IDX_TO_GENRE,
        label2id                = GENRE_TO_IDX,
        ignore_mismatched_sizes = True
    )
    nn.init.xavier_uniform_(model.classifier.dense.weight)
    nn.init.zeros_(model.classifier.dense.bias)

    state = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model = model.to(DEVICE)
    model.eval()
    print('Model loaded and in eval mode ✅')
    return model


# ── TTA Inference ────────────────────────────────────────────────────────────

def predict_tta(model, feature_extractor, audio,
                noise_files=None, n_crops=N_TTA):
    """
    Test-Time Augmentation: average softmax probabilities across N crops.

    Strategy:
      - Crop 0: deterministic centre crop (clean baseline)
      - Crops 1..N-1: random crops with mild ESC-50 noise injection

    Averaging probabilities (not logits) is more numerically stable
    and better calibrated for ensemble predictions.

    Args:
        model: Fine-tuned AST model in eval mode
        feature_extractor: ASTFeatureExtractor
        audio: Raw waveform array
        noise_files: ESC-50 noise paths for augmented crops
        n_crops: Number of TTA crops

    Returns:
        Predicted class index (int)
    """
    crops = [center_crop(audio)]          # Crop 0: clean centre crop
    for _ in range(n_crops - 1):
        crop = random_crop(audio)
        if noise_files:
            crop = add_esc50_noise(crop, noise_files, prob=0.5,
                                   scale_range=(0.02, 0.12))
        crop = peak_normalize(crop)
        crops.append(crop)

    prob_acc = None
    for crop in crops:
        inp = feature_extractor(
            crop, sampling_rate=SAMPLE_RATE, return_tensors='pt'
        )
        with torch.no_grad():
            logits = model(
                input_values=inp['input_values'].to(DEVICE)
            ).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        prob_acc = probs if prob_acc is None else prob_acc + probs

    return int(np.argmax(prob_acc))


# ── Main Inference ───────────────────────────────────────────────────────────

def main():
    # Load feature extractor
    fe = ASTFeatureExtractor.from_pretrained(MODEL_NAME)
    print(f'Feature extractor: {MODEL_NAME} | SR={fe.sampling_rate}')

    # Load model
    model = load_model(MODEL_PATH)

    # Load noise files for TTA augmentation
    noise_files = build_noise_pool(ESC_DIR, max_files=200)
    print(f'Noise pool: {len(noise_files)} files')

    # Load test CSV
    test_df = pd.read_csv(os.path.join(DATA_ROOT, 'test.csv'))
    print(f'Test samples: {len(test_df)}')
    print(f'TTA crops per sample: {N_TTA}')
    print(f'Estimated time: ~{len(test_df) * N_TTA // 60} mins\n')

    # Generate predictions
    ids, preds = [], []
    missing    = 0

    for _, row in tqdm(test_df.iterrows(),
                       total=len(test_df),
                       desc=f'TTA Inference (x{N_TTA})'):
        audio = load_mashup_audio(row['id'], MASHUP_DIR)

        if audio.max() < 1e-4:
            missing += 1

        pred_idx = predict_tta(model, fe, audio,
                               noise_files=noise_files,
                               n_crops=N_TTA)
        ids.append(row['id'])
        preds.append(IDX_TO_GENRE[pred_idx])

    print(f'\nMissing/silent mashups: {missing}')

    # Save submission
    submission = pd.DataFrame({'id': ids, 'genre': preds})
    submission.to_csv(OUTPUT_CSV, index=False)

    print(f'\n{"="*50}')
    print(f'✅  Submission saved: {OUTPUT_CSV}')
    print(f'{"="*50}')
    print(f'\nGenre distribution:')
    print(submission['genre'].value_counts().to_string())
    print(f'\nSample predictions:')
    print(submission.head(10).to_string(index=False))

    return submission


if __name__ == '__main__':
    main()
