"""
train.py — AST Two-Stage Fine-Tuning Training Pipeline
Roll No: 23f3001576 | Project: Messy Mashup Music Genre Classification

Usage:
    python src/train.py

Requires:
    - Competition data at /kaggle/input/jan-2026-dl-gen-ai-project/
    - GPU (CUDA) recommended
    - pip install -r requirements.txt
"""

import os
import math
import random
import warnings
import numpy as np
import torch
import torch.nn as nn
import wandb
from torch.utils.data import Dataset, DataLoader
from transformers import (
    ASTFeatureExtractor,
    ASTForAudioClassification,
    get_cosine_schedule_with_warmup
)
from torchmetrics.classification import MulticlassF1Score
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report

from utils import (
    GENRES, GENRE_TO_IDX, IDX_TO_GENRE, N_CLASSES,
    SAMPLE_RATE, MAX_LEN, STEMS,
    build_song_index, build_noise_pool,
    load_wav, peak_normalize, random_crop, center_crop,
    augment, time_stretch, volume_jitter, add_esc50_noise
)

warnings.filterwarnings('ignore')

# ── Reproducibility ──────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# ── Config ───────────────────────────────────────────────────────────────────
DATA_ROOT  = '/kaggle/input/jan-2026-dl-gen-ai-project/messy_mashup'
STEMS_DIR  = os.path.join(DATA_ROOT, 'genres_stems')
ESC_DIR    = os.path.join(DATA_ROOT, 'ESC-50-master', 'audio')
MODEL_NAME = 'MIT/ast-finetuned-audioset-10-10-0.4593'
SAVE_DIR   = '/kaggle/working'

HYPERPARAMS = {
    "audio_specs": {
        "hz"             : SAMPLE_RATE,
        "clip_length_sec": 20,
    },
    "training_params": {
        "bsz"                        : 6,
        "grad_accum_steps"           : 2,
        "synthetic_samples_per_epoch": 5000,
        "warmup_epochs"              : 3,
        "finetune_epochs"            : 5,
        "warmup_patience"            : 2,
        "finetune_patience"          : 3,
    },
    "optimization": {
        "base_lr"          : 2e-5,
        "warmup_lr"        : 3e-4,
        "head_lr_multiplier": 10,
        "weight_decay"     : 0.01,
        "smoothing"        : 0.1,
    },
    "augmentations": {
        "noise_prob"     : 0.7,
        "noise_scale"    : (0.03, 0.20),
        "speed_alter_prob": 0.4,
        "speed_range"    : (0.88, 1.12),
        "vol_jitter"     : (0.7, 1.3),
        "stem_drop_prob" : 0.25,
    },
    "inference": {
        "tta_iterations": 5
    }
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')


# ── Datasets ─────────────────────────────────────────────────────────────────

class TrainDataset(Dataset):
    """
    Synthetic mashup generator for training.
    Generates N_TRAIN samples on-the-fly each epoch:
      - Picks a random genre
      - Mixes stems from different songs of that genre (cross-song mixing)
      - Applies full augmentation pipeline
    """
    def __init__(self, song_db, feature_extractor, noise_files, n_samples):
        self.db      = song_db
        self.fe      = feature_extractor
        self.noise   = noise_files
        self.n       = n_samples
        reps         = math.ceil(n_samples / N_CLASSES)
        self.seq     = (GENRES * reps)[:n_samples]
        random.shuffle(self.seq)
        cfg          = HYPERPARAMS["augmentations"]
        self.cfg     = cfg

    def __len__(self):
        return self.n

    def _mix_stems(self, genre):
        songs = self.db[genre]
        mix   = np.zeros(MAX_LEN, dtype=np.float32)
        n_ok  = 0
        for stem in STEMS:
            # Stem dropout — simulates missing/quiet stems
            if random.random() < self.cfg["stem_drop_prob"]:
                continue
            sp  = random.choice(songs)
            y   = load_wav(os.path.join(sp, stem))
            y   = time_stretch(y,
                               prob=self.cfg["speed_alter_prob"],
                               rate_range=self.cfg["speed_range"])
            y   = volume_jitter(y, scale_range=self.cfg["vol_jitter"])
            y   = random_crop(y)
            mix += y
            n_ok += 1
        if n_ok == 0:  # Fallback — load all stems without dropout
            for stem in STEMS:
                sp   = random.choice(songs)
                y    = load_wav(os.path.join(sp, stem))
                mix += random_crop(y)
            n_ok = len(STEMS)
        return mix / n_ok

    def __getitem__(self, idx):
        while True:
            try:
                genre = self.seq[idx % self.n]
                audio = self._mix_stems(genre)
                audio = peak_normalize(audio)
                audio = add_esc50_noise(audio, self.noise,
                                        prob=self.cfg["noise_prob"],
                                        scale_range=self.cfg["noise_scale"])
                audio = peak_normalize(audio)
                inp   = self.fe(audio, sampling_rate=SAMPLE_RATE,
                                return_tensors='pt')
                return {
                    'input_values': inp['input_values'].squeeze(0),
                    'label'       : torch.tensor(GENRE_TO_IDX[genre],
                                                 dtype=torch.long)
                }
            except Exception:
                idx = random.randint(0, self.n - 1)


class ValDataset(Dataset):
    """
    Validation dataset using real songs with deterministic centre crop.
    No augmentation — ensures reproducible F1 measurements.
    """
    def __init__(self, song_db, feature_extractor):
        self.fe      = feature_extractor
        self.samples = [
            (genre, sp)
            for genre in GENRES
            for sp in song_db[genre]
        ]
        print(f'Val samples: {len(self.samples)}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        genre, sp = self.samples[idx]
        mix = np.zeros(MAX_LEN, dtype=np.float32)
        for stem in STEMS:
            y    = load_wav(os.path.join(sp, stem))
            y    = center_crop(y)
            mix += y
        mix = peak_normalize(mix / len(STEMS))
        inp = self.fe(mix, sampling_rate=SAMPLE_RATE, return_tensors='pt')
        return {
            'input_values': inp['input_values'].squeeze(0),
            'label'       : torch.tensor(GENRE_TO_IDX[genre], dtype=torch.long)
        }


# ── Training Helper ──────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, f1_metric,
              optimizer=None, scheduler=None, grad_accum=1):
    """
    Run one train or validation epoch.
    Pass optimizer=None for evaluation mode.
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    f1_metric.reset()
    total_loss = 0.0
    if is_train:
        optimizer.zero_grad()

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for step, batch in enumerate(loader):
            iv  = batch['input_values'].to(DEVICE)
            lbl = batch['label'].to(DEVICE)
            out = model(input_values=iv)

            if is_train:
                loss = criterion(out.logits, lbl) / grad_accum
                loss.backward()
                if (step + 1) % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    if scheduler:
                        scheduler.step()
                    optimizer.zero_grad()
                total_loss += loss.item() * grad_accum

            f1_metric.update(out.logits.argmax(-1), lbl)

    return total_loss / max(len(loader), 1), f1_metric.compute().item()


# ── Main Training ────────────────────────────────────────────────────────────

def main():
    cfg_train = HYPERPARAMS["training_params"]
    cfg_opt   = HYPERPARAMS["optimization"]

    # Build data index
    print('\nIndexing songs...')
    song_db     = build_song_index(STEMS_DIR)
    noise_files = build_noise_pool(ESC_DIR)
    print(f'Noise pool: {len(noise_files)} files')

    # Train / val split (85% / 15% per genre)
    train_db, val_db = {}, {}
    for genre in GENRES:
        songs = song_db[genre][:]
        random.shuffle(songs)
        cut = max(1, int(len(songs) * 0.15))
        val_db[genre]   = songs[:cut]
        train_db[genre] = songs[cut:]

    # Feature extractor
    fe = ASTFeatureExtractor.from_pretrained(MODEL_NAME)
    print(f'Feature extractor loaded | SR={fe.sampling_rate}')

    # Datasets & loaders
    train_ds = TrainDataset(train_db, fe, noise_files,
                            cfg_train["synthetic_samples_per_epoch"])
    val_ds   = ValDataset(val_db, fe)

    train_loader = DataLoader(train_ds,
                              batch_size=cfg_train["bsz"],
                              shuffle=True,
                              num_workers=0,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,
                              batch_size=cfg_train["bsz"],
                              shuffle=False,
                              num_workers=0,
                              pin_memory=True)

    # Model
    print(f'\nLoading {MODEL_NAME}...')
    model = ASTForAudioClassification.from_pretrained(
        MODEL_NAME,
        num_labels              = N_CLASSES,
        id2label                = IDX_TO_GENRE,
        label2id                = GENRE_TO_IDX,
        ignore_mismatched_sizes = True
    )
    # Xavier init prevents class collapse
    nn.init.xavier_uniform_(model.classifier.dense.weight)
    nn.init.zeros_(model.classifier.dense.bias)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=cfg_opt["smoothing"]
    )
    f1_metric = MulticlassF1Score(
        num_classes=N_CLASSES, average='macro'
    ).to(DEVICE)

    # W&B
    wandb.init(
        project = '23f3001576-t12026',
        name    = 'ast_finetune_milestone5',
        reinit  = True,
        config  = {**HYPERPARAMS, "model": MODEL_NAME}
    )

    # ── STAGE 1: Freeze backbone, train head only ────────────────────────────
    for p in model.base_model.parameters():
        p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\nStage 1 — {trainable:,} trainable params (head only)')

    opt1   = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg_opt["warmup_lr"], weight_decay=cfg_opt["weight_decay"]
    )
    tot1   = (len(train_loader) // cfg_train["grad_accum_steps"]) * cfg_train["warmup_epochs"]
    sch1   = get_cosine_schedule_with_warmup(opt1, tot1 // 10, tot1)

    best1, wait = 0.0, 0
    print(f'\n{"="*50}')
    print(f'STAGE 1 — Head Warmup ({cfg_train["warmup_epochs"]} epochs)')
    print(f'{"="*50}\n')

    for ep in range(cfg_train["warmup_epochs"]):
        tl, tf = run_epoch(model, train_loader, criterion, f1_metric,
                           opt1, sch1, cfg_train["grad_accum_steps"])
        _,  vf = run_epoch(model, val_loader, criterion, f1_metric)
        print(f'[S1 {ep+1}/{cfg_train["warmup_epochs"]}] '
              f'loss={tl:.4f}  train_f1={tf:.4f}  val_f1={vf:.4f}')
        wandb.log({'stage': 1, 'epoch': ep+1,
                   'train_loss': tl, 'train_f1': tf, 'val_f1': vf})
        if vf > best1:
            best1 = vf
            torch.save(model.state_dict(),
                       os.path.join(SAVE_DIR, 'ckpt_stage1.pt'))
            wait = 0
            print(f'  ✅ Stage 1 best saved (val_f1={best1:.4f})')
        else:
            wait += 1
            if wait >= cfg_train["warmup_patience"]:
                print('  Early stop Stage 1')
                break

    # ── STAGE 2: Unfreeze all, full fine-tune ───────────────────────────────
    model.load_state_dict(
        torch.load(os.path.join(SAVE_DIR, 'ckpt_stage1.pt'))
    )
    for p in model.parameters():
        p.requires_grad = True
    print(f'\nStage 2 — all params unfrozen')

    head_lr = cfg_opt["base_lr"] * cfg_opt["head_lr_multiplier"]
    opt2 = torch.optim.AdamW([
        {'params': model.base_model.parameters(),
         'lr'    : cfg_opt["base_lr"]},
        {'params': model.classifier.parameters(),
         'lr'    : head_lr}
    ], weight_decay=cfg_opt["weight_decay"])

    tot2 = (len(train_loader) // cfg_train["grad_accum_steps"]) \
           * cfg_train["finetune_epochs"]
    sch2 = get_cosine_schedule_with_warmup(opt2, tot2 // 10, tot2)

    best2, wait = 0.0, 0
    print(f'\n{"="*50}')
    print(f'STAGE 2 — Full Fine-Tune ({cfg_train["finetune_epochs"]} epochs)')
    print(f'Base LR={cfg_opt["base_lr"]}  Head LR={head_lr}')
    print(f'{"="*50}\n')

    for ep in range(cfg_train["finetune_epochs"]):
        tl, tf = run_epoch(model, train_loader, criterion, f1_metric,
                           opt2, sch2, cfg_train["grad_accum_steps"])
        _,  vf = run_epoch(model, val_loader, criterion, f1_metric)
        print(f'[S2 {ep+1}/{cfg_train["finetune_epochs"]}] '
              f'loss={tl:.4f}  train_f1={tf:.4f}  val_f1={vf:.4f}')
        wandb.log({'stage': 2,
                   'epoch': cfg_train["warmup_epochs"] + ep + 1,
                   'train_loss': tl, 'train_f1': tf, 'val_f1': vf})
        if vf > best2:
            best2 = vf
            torch.save(model.state_dict(),
                       os.path.join(SAVE_DIR, 'production_model.pth'))
            wait = 0
            print(f'  ✅ Stage 2 best saved (val_f1={best2:.4f})')
        else:
            wait += 1
            if wait >= cfg_train["finetune_patience"]:
                print('  Early stop Stage 2')
                break

    wandb.log({'stage1_best_f1': best1, 'stage2_best_f1': best2})
    wandb.finish()
    print(f'\n🏆 Training complete!')
    print(f'   Stage 1 best val F1: {best1:.4f}')
    print(f'   Stage 2 best val F1: {best2:.4f}')
    print(f'   Model saved: {SAVE_DIR}/production_model.pth')


if __name__ == '__main__':
    main()
