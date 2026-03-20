"""
utils.py — Audio Loading, Augmentation & Preprocessing Utilities
Roll No: 23f3001576 | Project: Messy Mashup Music Genre Classification
"""

import os
import random
import numpy as np
import librosa

# ── Constants ────────────────────────────────────────────────────────────────
SAMPLE_RATE    = 16000
CLIP_SEC       = 20
MAX_LEN        = SAMPLE_RATE * CLIP_SEC
STEMS          = ['drums.wav', 'vocals.wav', 'bass.wav', 'other.wav']
GENRES         = sorted(['blues', 'classical', 'country', 'disco', 'hiphop',
                          'jazz', 'metal', 'pop', 'reggae', 'rock'])
GENRE_TO_IDX   = {g: i for i, g in enumerate(GENRES)}
IDX_TO_GENRE   = {i: g for g, i in GENRE_TO_IDX.items()}
N_CLASSES      = len(GENRES)

# ── Audio Loading ────────────────────────────────────────────────────────────

def load_wav(file_path, sr=SAMPLE_RATE):
    """
    Load a WAV file at the target sample rate.
    Returns a float32 numpy array.
    """
    waveform, _ = librosa.load(file_path, sr=sr, mono=True)
    return waveform.astype(np.float32)


def peak_normalize(waveform):
    """
    Normalize waveform to peak amplitude of 1.0.
    Prevents audio clipping — divides by max absolute value.
    """
    return waveform / (np.max(np.abs(waveform)) + 1e-6)


def mix_stems(song_path, stems=STEMS, sr=SAMPLE_RATE, duration=CLIP_SEC):
    """
    Load all 4 stems from a song folder, mix to mono, peak-normalize.
    Returns a fixed-length float32 array of shape (MAX_LEN,).

    Args:
        song_path: Path to song folder containing stem wav files
        stems: List of stem filenames to load
        sr: Target sample rate
        duration: Clip duration in seconds

    Returns:
        Normalized mixed audio array
    """
    max_len = sr * duration
    mixed   = np.zeros(max_len, dtype=np.float32)
    n_ok    = 0

    for stem in stems:
        fp = os.path.join(song_path, stem)
        if not os.path.exists(fp):
            continue
        try:
            y, _ = librosa.load(fp, sr=sr, mono=True, duration=duration)
            y    = y[:max_len] if len(y) >= max_len \
                   else np.pad(y, (0, max_len - len(y)))
            mixed  += y
            n_ok   += 1
        except Exception:
            continue

    if n_ok > 0:
        mixed /= n_ok

    peak = np.max(np.abs(mixed))
    return (mixed / peak).astype(np.float32) if peak > 1e-6 else mixed


# ── Windowing ────────────────────────────────────────────────────────────────

def random_crop(waveform, length=MAX_LEN):
    """
    Extract a random segment of fixed length — used during training.
    Pads with zeros if waveform is shorter than target length.
    """
    if len(waveform) <= length:
        return np.pad(waveform, (0, length - len(waveform)))
    start = random.randint(0, len(waveform) - length)
    return waveform[start:start + length]


def center_crop(waveform, length=MAX_LEN):
    """
    Extract the centre segment of fixed length — used during validation/inference.
    Deterministic: always returns the same crop for the same input.
    """
    if len(waveform) <= length:
        return np.pad(waveform, (0, length - len(waveform)))
    start = (len(waveform) - length) // 2
    return waveform[start:start + length]


# ── Augmentation ─────────────────────────────────────────────────────────────

def add_esc50_noise(waveform, noise_files, prob=0.7, scale_range=(0.03, 0.20)):
    """
    Add a randomly selected ESC-50 environmental noise clip.
    Directly mirrors how test mashups are constructed.

    Args:
        waveform: Input audio array
        noise_files: List of paths to ESC-50 noise wav files
        prob: Probability of applying noise
        scale_range: (min, max) noise volume scale

    Returns:
        Noisy waveform (same length as input)
    """
    if random.random() >= prob or not noise_files:
        return waveform

    noise_path = random.choice(noise_files)
    try:
        noise = load_wav(noise_path)
    except Exception:
        return waveform

    n = len(waveform)
    if len(noise) >= n:
        start = random.randint(0, len(noise) - n)
        noise = noise[start:start + n]
    else:
        noise = np.pad(noise, (0, n - len(noise)))

    scale = random.uniform(*scale_range)
    return waveform + scale * noise


def time_stretch(waveform, prob=0.4, rate_range=(0.88, 1.12)):
    """
    Randomly speed up or slow down playback without pitch change.
    Simulates the tempo synchronisation applied to test mashup stems.

    Args:
        waveform: Input audio array
        prob: Probability of applying stretch
        rate_range: (min, max) stretch rate

    Returns:
        Time-stretched waveform (may differ in length — caller must re-crop)
    """
    if random.random() >= prob:
        return waveform
    rate = random.uniform(*rate_range)
    try:
        return librosa.effects.time_stretch(waveform, rate=rate)
    except Exception:
        return waveform


def volume_jitter(waveform, scale_range=(0.7, 1.3)):
    """
    Apply random volume scaling — simulates instrument balance variation.
    """
    return waveform * random.uniform(*scale_range)


def augment(waveform, noise_files=None, max_len=MAX_LEN):
    """
    Full augmentation pipeline applied during training.
    Order: gain → time stretch → re-crop → noise → normalise.

    Args:
        waveform: Input audio array
        noise_files: ESC-50 noise file paths (None = skip noise)
        max_len: Target output length

    Returns:
        Augmented, normalized, fixed-length audio array
    """
    y = volume_jitter(waveform)
    y = time_stretch(y)
    y = random_crop(y, max_len)          # re-crop after possible length change
    if noise_files:
        y = add_esc50_noise(y, noise_files)
    return peak_normalize(y)


# ── Song Index Builder ───────────────────────────────────────────────────────

def build_song_index(stems_dir, stems=STEMS):
    """
    Scan the genres_stems directory and collect all valid song folder paths.
    A song is 'valid' only if ALL required stem files exist.

    Args:
        stems_dir: Path to genres_stems directory
        stems: List of required stem filenames

    Returns:
        Dict mapping genre name -> list of valid song folder paths
    """
    index = {}
    for genre in GENRES:
        genre_dir = os.path.join(stems_dir, genre)
        valid     = []
        for song in sorted(os.listdir(genre_dir)):
            song_path = os.path.join(genre_dir, song)
            if os.path.isdir(song_path) and all(
                os.path.isfile(os.path.join(song_path, s)) for s in stems
            ):
                valid.append(song_path)
        index[genre] = valid
        print(f"  {genre:12s}: {len(valid)} songs")
    return index


def build_noise_pool(esc_dir, max_files=200):
    """
    Collect ESC-50 noise file paths from the noise directory.

    Args:
        esc_dir: Path to ESC-50 audio directory
        max_files: Maximum number of noise files to load

    Returns:
        List of noise file paths
    """
    files = [
        os.path.join(esc_dir, f)
        for f in sorted(os.listdir(esc_dir))
        if f.endswith('.wav')
    ]
    return files[:max_files]


# ── Mashup Path Resolution ───────────────────────────────────────────────────

def resolve_mashup_path(mashup_id, mashup_dir):
    """
    Resolve a test mashup ID to its folder path.
    Handles different ID formats (raw, zfill4, zfill5, fuzzy match).

    Args:
        mashup_id: Integer or string ID from test.csv
        mashup_dir: Path to mashups directory

    Returns:
        Folder path string, or None if not found
    """
    raw          = str(mashup_id)
    all_folders  = sorted(os.listdir(mashup_dir))

    for candidate in [raw, raw.zfill(4), raw.zfill(5)]:
        p = os.path.join(mashup_dir, candidate)
        if os.path.isdir(p):
            return p

    # Fuzzy match — strip leading zeros
    for folder in all_folders:
        if folder.lstrip('0') == raw.lstrip('0'):
            return os.path.join(mashup_dir, folder)

    return None


def load_mashup_audio(mashup_id, mashup_dir, sr=SAMPLE_RATE, max_len=MAX_LEN):
    """
    Load and mix all wav files from a test mashup folder.

    Args:
        mashup_id: Mashup ID from test.csv
        mashup_dir: Path to mashups directory
        sr: Target sample rate
        max_len: Target audio length in samples

    Returns:
        Mixed, normalized audio array of length max_len
    """
    folder = resolve_mashup_path(mashup_id, mashup_dir)

    if folder is None:
        return np.zeros(max_len, dtype=np.float32)

    wavs = [f for f in os.listdir(folder) if f.endswith('.wav')]
    if not wavs:
        return np.zeros(max_len, dtype=np.float32)

    mix = np.zeros(max_len, dtype=np.float32)
    n   = 0
    for w in wavs:
        try:
            y, _ = librosa.load(os.path.join(folder, w), sr=sr, mono=True)
            y    = y[:max_len] if len(y) >= max_len \
                   else np.pad(y, (0, max_len - len(y)))
            mix += y
            n   += 1
        except Exception:
            continue

    if n == 0:
        return mix

    peak = np.max(np.abs(mix / n))
    return (mix / n / peak).astype(np.float32) if peak > 1e-6 else (mix / n)
