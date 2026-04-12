# coding: utf-8
"""
==========================================================================================
                    SPEAKER RECOGNITION BASELINE + PLDA
                    Metric: Precision@K

    SIMILARITY_METRIC options:
    - "cosine" (baseline, fast)
    - "plda" (best accuracy, needs training)
==========================================================================================
"""
import os
import sys

# ========== WINDOWS FIX ==========
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["SB_DISABLE_K2"] = "1"
os.environ["SPEECHBRAIN_K2"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


class K2Blocker:
    def find_module(self, fullname, path=None):
        if fullname == 'k2' or fullname.startswith('k2.') or fullname.startswith('k2_fsa'):
            return self
        return None

    def load_module(self, fullname):
        raise ImportError(f"K2 is blocked: {fullname}")


sys.meta_path.insert(0, K2Blocker())

import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import numpy as np
import soundfile as sf
import pandas as pd
from tqdm import tqdm
import threading
import json

try:
    torch._dynamo.config.suppress_errors = True
except:
    pass

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"🔥 Using device: {device}")

# =========================================================================================
#                                   CONFIGURATION
# =========================================================================================
TARGET_SR = 16000
DATASET_PATH = "train"

NUM_SPEAKERS = 500
MAX_FILES_PER_SPEAKER = 50
MIN_DURATION_MS = 300
TARGET_DURATION_SEC = 4.0  # 🆕 Целевая длительность для коротких файлов

# 🎯 SIMILARITY METRIC SELECTOR
# Options: "cosine" (fast), "plda" (slower but better)
SIMILARITY_METRIC = "plda"

# PLDA training config (only used if SIMILARITY_METRIC == "plda")
PLDA_EPOCHS = 30

# Precision@K config
K_VALUES = [1, 2, 3, 5, 10, 20, 50, 100]


# =========================================================================================
#                                PLDA IMPLEMENTATION
# =========================================================================================
class SimplePLDA:
    """
    🎯 PLDA - Probabilistic Linear Discriminant Analysis

    Learns:
    - Within-speaker variance (how one speaker varies)
    - Between-speaker variance (how speakers differ)

    Expected improvement: +3-7% on all metrics
    """

    def __init__(self, embed_dim=192):
        self.embed_dim = embed_dim
        self.mean = None
        self.within_cov = None
        self.between_cov = None
        self.precision = None

    def fit(self, embeddings, labels, epochs=30):
        """Train PLDA on dataset"""
        print(f"\n🎓 Training PLDA ({epochs} iterations)...")

        embeddings = embeddings.cpu()
        labels = np.array(labels)

        # Global mean
        self.mean = embeddings.mean(dim=0)
        centered = embeddings - self.mean

        # Initialize covariances
        self.within_cov = torch.eye(self.embed_dim) * 0.1
        self.between_cov = torch.eye(self.embed_dim) * 0.1

        # EM-like iterations
        for epoch in tqdm(range(epochs), desc="PLDA training"):
            # E-step: compute speaker statistics
            speaker_data = {}
            for emb, label in zip(centered, labels):
                if label not in speaker_data:
                    speaker_data[label] = []
                speaker_data[label].append(emb)

            speaker_means = {}
            for label, embs in speaker_data.items():
                speaker_means[label] = torch.stack(embs).mean(dim=0)

            # M-step: update covariances

            # Within-speaker covariance
            within_sum = torch.zeros(self.embed_dim, self.embed_dim)
            total_samples = 0

            for label, embs in speaker_data.items():
                spk_mean = speaker_means[label]
                for emb in embs:
                    diff = emb - spk_mean
                    within_sum += torch.outer(diff, diff)
                    total_samples += 1

            self.within_cov = within_sum / total_samples

            # Between-speaker covariance
            between_sum = torch.zeros(self.embed_dim, self.embed_dim)

            for label, embs in speaker_data.items():
                spk_mean = speaker_means[label]
                diff = spk_mean  # already centered by global mean
                between_sum += len(embs) * torch.outer(diff, diff)

            self.between_cov = between_sum / len(speaker_data)

            # Regularization for stability
            reg = 1e-3
            self.within_cov += reg * torch.eye(self.embed_dim)
            self.between_cov += reg * torch.eye(self.embed_dim)

        # Precompute precision matrix (inverse of within_cov)
        try:
            self.precision = torch.linalg.inv(self.within_cov)
        except:
            print("   ⚠️  Using diagonal precision matrix")
            diag = torch.diag(self.within_cov)
            self.precision = torch.diag(1.0 / (diag + 1e-3))

        print("   ✅ PLDA training complete")

    def score_batch(self, query_emb, gallery_embs):
        """
        Compute PLDA scores for one query vs all gallery embeddings

        Args:
            query_emb: (embed_dim,)
            gallery_embs: (N, embed_dim)

        Returns:
            scores: (N,) numpy array
        """
        query_emb = query_emb.cpu()
        gallery_embs = gallery_embs.cpu()

        # Center
        query_c = query_emb - self.mean
        gallery_c = gallery_embs - self.mean

        # Compute differences
        # diff[i] = query - gallery[i]
        diff = query_c.unsqueeze(0) - gallery_c  # (N, embed_dim)

        # PLDA score = -0.5 * diff^T @ precision @ diff
        # Vectorized: scores[i] = -0.5 * sum(diff[i] * (precision @ diff[i]))
        scores = -0.5 * torch.sum(diff @ self.precision * diff, dim=1)

        return scores.numpy()


# =========================================================================================
#                                MODEL LOADER
# =========================================================================================
class ModelLoader:
    _lock = threading.Lock()
    _ecapa = None
    _loading = False

    @classmethod
    def get_ecapa(cls):
        if cls._ecapa is not None:
            return cls._ecapa

        with cls._lock:
            if cls._ecapa is not None:
                return cls._ecapa

            if cls._loading:
                return None

            cls._loading = True

            try:
                print("📥 Loading ECAPA-TDNN...")
                from speechbrain.inference.speaker import EncoderClassifier

                cls._ecapa = EncoderClassifier.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb",
                    run_opts={"device": str(device)}
                )
                print("✅ ECAPA loaded")
            except Exception as e:
                print(f"❌ ECAPA failed: {e}")
                cls._ecapa = None
            finally:
                cls._loading = False

            return cls._ecapa


# =========================================================================================
#                                AUDIO PROCESSING
# =========================================================================================
def load_audio(path):
    try:
        wav, sr = sf.read(path)

        if len(wav.shape) > 1:
            wav = wav.mean(axis=1)

        wav = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)

        if sr != TARGET_SR:
            wav = F.interpolate(
                wav.unsqueeze(0),
                size=int(wav.shape[1] * TARGET_SR / sr),
                mode="linear",
                align_corners=False
            ).squeeze(0)

        return wav, TARGET_SR
    except:
        return None, None


def pad_audio_to_duration(waveform, target_duration_sec, sample_rate):
    """
    🆕 Повторяет аудио до достижения целевой длительности

    Args:
        waveform: torch.Tensor shape (1, samples)
        target_duration_sec: float, целевая длительность в секундах
        sample_rate: int, частота дискретизации

    Returns:
        torch.Tensor: дополненная форма волны
    """
    target_samples = int(target_duration_sec * sample_rate)
    current_samples = waveform.shape[1]

    if current_samples >= target_samples:
        # Уже достаточно длинное
        return waveform

    # Сколько раз нужно повторить (с округлением вверх)
    num_repeats = int(np.ceil(target_samples / current_samples))

    # Повторяем
    repeated = waveform.repeat(1, num_repeats)

    # Обрезаем до нужной длины
    repeated = repeated[:, :target_samples]

    return repeated


def preprocess_audio(waveform):
    # Normalize
    waveform = waveform - waveform.mean()
    waveform = waveform / (waveform.abs().max() + 1e-6)
    return waveform.to(device)


def get_embedding(audio_path):
    waveform, sr = load_audio(audio_path)

    if waveform is None:
        return None, "load_error"

    # Проверка минимальной длительности
    min_samples = int(TARGET_SR * MIN_DURATION_MS / 1000)
    if waveform.shape[1] < min_samples:
        return None, "too_short"

    try:
        # 🆕 Дополняем короткие файлы до 4 секунд
        duration_sec = waveform.shape[1] / TARGET_SR

        if duration_sec < TARGET_DURATION_SEC:
            waveform = pad_audio_to_duration(waveform, TARGET_DURATION_SEC, TARGET_SR)

        waveform = preprocess_audio(waveform)

        ecapa = ModelLoader.get_ecapa()
        if ecapa is None:
            return None, "model_not_loaded"

        with torch.no_grad():
            embedding = ecapa.encode_batch(waveform).squeeze()

        embedding = F.normalize(embedding, dim=-1)

        return embedding, "ok"

    except Exception as e:
        return None, f"error: {e}"


# =========================================================================================
#                              DATASET SCANNING
# =========================================================================================
def scan_dataset():
    print("\n" + "=" * 80)
    print("🔍 SCANNING DATASET")
    print("=" * 80)

    ecapa = ModelLoader.get_ecapa()
    if ecapa is None:
        print("❌ Failed to load model!")
        return []

    speakers = sorted([
        d for d in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, d))
    ])[:NUM_SPEAKERS]

    data = []  # (speaker_label, embedding, filepath, global_idx)

    global_idx = 0
    padded_count = 0  # 🆕 Счётчик дополненных файлов

    for spk in tqdm(speakers, desc="Processing speakers"):
        path = os.path.join(DATASET_PATH, spk)

        files = []
        for root, _, fs in os.walk(path):
            for f in fs:
                if f.lower().endswith(('.wav', '.flac', '.mp3', '.m4a')):
                    files.append(os.path.join(root, f))

        files = sorted(files)[:MAX_FILES_PER_SPEAKER]

        for f in files:
            emb, status = get_embedding(f)
            if emb is not None:
                data.append((spk, emb, f, global_idx))

                # 🆕 Отслеживаем дополненные файлы
                wav, sr = load_audio(f)
                if wav is not None:
                    duration_sec = wav.shape[1] / TARGET_SR
                    if duration_sec < TARGET_DURATION_SEC:
                        padded_count += 1

                global_idx += 1

    print(f"\n✅ Loaded {len(data)} samples from {len(set([x[0] for x in data]))} speakers")
    print(f"🔄 Padded {padded_count} files to {TARGET_DURATION_SEC}s")  # 🆕

    # Statistics
    speaker_counts = {}
    for spk, _, _, _ in data:
        speaker_counts[spk] = speaker_counts.get(spk, 0) + 1

    print(f"   Min samples/speaker: {min(speaker_counts.values())}")
    print(f"   Max samples/speaker: {max(speaker_counts.values())}")
    print(f"   Avg samples/speaker: {sum(speaker_counts.values()) / len(speaker_counts):.1f}")

    return data


# =========================================================================================
#                              PRECISION@K METRIC
# =========================================================================================
def precision_at_k_from_indices(indices, labels, ks=(1, 5, 10)):
    n = len(labels)
    max_k = indices.shape[1]

    metrics = {}

    for k in ks:
        if k > max_k:
            print(f"⚠️  Warning: k={k} > max_k={max_k}, skipping")
            continue

        correct = 0

        for i in range(n):
            query_label = labels[i]
            neighbor_labels = labels[indices[i, :k]]
            matches = np.sum(neighbor_labels == query_label)
            correct += matches / k

        metrics[f"precision@{k}"] = correct / n

    return metrics


# =========================================================================================
#                              EVALUATION
# =========================================================================================
def evaluate_precision_at_k(data, k_values=[1, 5, 10], metric_type="cosine"):
    """
    Вычисляет Precision@K для датасета

    Args:
        metric_type: "cosine" or "plda"
    """
    print("\n" + "=" * 80)
    print(f"📊 PRECISION@K EVALUATION (Metric: {metric_type})")
    print("=" * 80)

    # Извлекаем компоненты
    speakers = [x[0] for x in data]
    embeddings = torch.stack([x[1] for x in data])
    filepaths = [x[2] for x in data]

    # Создаём mapping speaker -> integer label
    unique_speakers = sorted(set(speakers))
    speaker_to_label = {spk: idx for idx, spk in enumerate(unique_speakers)}
    labels = np.array([speaker_to_label[spk] for spk in speakers])

    n = len(embeddings)
    max_k = max(k_values)

    # Проверка и корректировка K
    if max_k >= n:
        print(f"⚠️  Warning: max(K_VALUES)={max_k} >= dataset_size={n}")
        print(f"   Adjusting max_k to {n - 1}")
        k_values = [k for k in k_values if k < n]
        if not k_values:
            k_values = [min(10, n - 1)]
        max_k = max(k_values)

    print(f"Dataset size: {n} samples")
    print(f"Number of speakers: {len(unique_speakers)}")
    print(f"K values: {k_values}")

    # Initialize PLDA if needed
    plda_model = None
    if metric_type == "plda":
        plda_model = SimplePLDA(embed_dim=embeddings.shape[1])
        plda_model.fit(embeddings, labels, epochs=PLDA_EPOCHS)

    # Compute similarity matrix
    print(f"Computing similarity matrix...")

    if metric_type == "cosine":
        # Standard cosine similarity
        similarity_matrix = torch.matmul(embeddings, embeddings.T).cpu().numpy()

    elif metric_type == "plda":
        # PLDA scoring
        similarity_matrix = np.zeros((n, n))

        for i in tqdm(range(n), desc="Computing PLDA scores"):
            # Use batch scoring for speed
            scores = plda_model.score_batch(embeddings[i], embeddings)
            similarity_matrix[i] = scores

    else:
        raise ValueError(f"Unknown metric: {metric_type}")

    # Для каждого сэмпла находим K ближайших соседей (исключая себя)
    indices = np.zeros((n, max_k), dtype=np.int64)

    print(f"Finding top-{max_k} neighbors for each sample...")

    for i in tqdm(range(n), desc="Building index"):
        # Сходства текущего сэмпла со всеми остальными
        sims = similarity_matrix[i].copy()

        # Исключаем себя (ставим -inf)
        sims[i] = -np.inf

        # Находим индексы top-K по убыванию сходства
        top_k_indices = np.argsort(sims)[::-1][:max_k]
        indices[i] = top_k_indices

    # Вычисляем Precision@K
    metrics = precision_at_k_from_indices(indices, labels, ks=tuple(k_values))

    # Красивый вывод результатов
    print(f"\n{'=' * 80}")
    print(f"📈 RESULTS")
    print(f"{'=' * 80}")
    print(f"{'K':<10} {'Precision':<15} {'Visual':<50}")
    print(f"{'-' * 80}")

    for k in k_values:
        if f"precision@{k}" in metrics:
            precision = metrics[f"precision@{k}"] * 100
            bar_length = int(precision / 2)
            bar = '█' * bar_length + '░' * (50 - bar_length)
            print(f"{k:<10} {precision:>6.2f}%        {bar}")

    print(f"{'=' * 80}\n")

    # Сохраняем submission.csv
    save_submission(indices, filepaths, max_k)

    # Сохраняем labels.npy
    np.save("labels.npy", labels)
    print("💾 Saved labels.npy")

    # Сохраняем metrics.json
    metrics_percent = {k: v * 100 for k, v in metrics.items()}
    with open("metrics.json", "w") as f:
        json.dump(metrics_percent, f, indent=2)
    print("💾 Saved metrics.json")

    return metrics, indices, labels


def save_submission(indices, filepaths, max_k):
    """Сохраняет submission.csv"""
    rows = []
    for i, filepath in enumerate(filepaths):
        neighbor_str = ",".join(str(idx) for idx in indices[i, :max_k])
        rows.append({
            "filepath": filepath,
            "neighbours": neighbor_str
        })

    df = pd.DataFrame(rows)
    df.to_csv("submission.csv", index=False)
    print(f"💾 Saved submission.csv with top-{max_k} neighbors")


# =========================================================================================
#                              VALIDATE SUBMISSION
# =========================================================================================
def validate_submission(submission_csv="submission.csv", labels_npy="labels.npy", k=10):
    """Валидация submission.csv"""
    print("\n" + "=" * 80)
    print("🔍 VALIDATING SUBMISSION")
    print("=" * 80)

    if not os.path.isfile(labels_npy):
        print(f"❌ {labels_npy} not found!")
        return

    labels = np.load(labels_npy, allow_pickle=True)
    n = len(labels)

    if not os.path.isfile(submission_csv):
        print(f"❌ {submission_csv} not found!")
        return

    df = pd.read_csv(submission_csv)

    if len(df) != n:
        print(f"❌ Submission has {len(df)} rows, expected {n}")
        return

    # Parse indices
    indices = []
    for row_idx, value in enumerate(df["neighbours"].fillna("").astype(str).tolist()):
        parts = [part.strip() for part in value.split(",")]

        if len(parts) < k:
            raise ValueError(f"Row {row_idx + 1}: expected at least {k} neighbors")

        row_indices = [int(part) for part in parts[:k]]
        indices.append(row_indices)

    indices = np.array(indices, dtype=np.int64)

    # Validate
    print(f"Validating {n} rows with K={k}...")

    for i in range(n):
        row = indices[i, :k]

        if np.any(row < 0):
            raise ValueError(f"Row {i + 1}: negative index")
        if np.any(row >= n):
            raise ValueError(f"Row {i + 1}: index out of range")
        if np.any(row == i):
            raise ValueError(f"Row {i + 1}: contains self-index")
        if len(np.unique(row)) != k:
            raise ValueError(f"Row {i + 1}: duplicate indices")

    print("✅ Submission is valid!")

    # Calculate metrics
    metrics = precision_at_k_from_indices(indices[:, :k], labels, ks=(k,))

    print(f"\n📊 Validation Metrics:")
    for key, value in metrics.items():
        print(f"   {key}: {value * 100:.2f}%")

    return metrics


# =========================================================================================
#                                MAIN
# =========================================================================================
def main():
    print("\n" + "=" * 80)
    print("🚀 SPEAKER RECOGNITION BASELINE + PLDA")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Speakers: {NUM_SPEAKERS}")
    print(f"Files per speaker: {MAX_FILES_PER_SPEAKER}")
    print(f"Target duration: {TARGET_DURATION_SEC}s")  # 🆕
    print(f"Similarity metric: {SIMILARITY_METRIC}")
    print(f"K values: {K_VALUES}")
    print("=" * 80)

    # Load data
    data = scan_dataset()

    if len(data) < 10:
        print("❌ Not enough data!")
        return

    # Evaluate
    metrics, indices, labels = evaluate_precision_at_k(
        data,
        k_values=K_VALUES,
        metric_type=SIMILARITY_METRIC
    )

    # Validate submission
    max_k_to_validate = min(max(K_VALUES), len(data) - 1)
    validate_submission("submission.csv", "labels.npy", k=max_k_to_validate)

    print("\n" + "=" * 80)
    print("✅ ALL DONE!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  📄 submission.csv")
    print("  📄 labels.npy")
    print("  📄 metrics.json")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()