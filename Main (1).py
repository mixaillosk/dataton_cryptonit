# coding: utf-8
"""
==========================================================================================
                    SPEAKER RECOGNITION WITH SPECTRAL VOICE DETECTION
                    Method: Find 5s window with max voice-like spectral content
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
MAX_FILES_PER_SPEAKER = 100
MIN_DURATION_MS = 300

# Processing config
TARGET_SECONDS = 5.0  # Целевая длина
SEARCH_HOP_SECONDS = 0.5  # Шаг поиска
CROSSFADE_MS = 15

# Voice frequency range (Hz)
# Человеческий голос: 85 Hz (низкий бас) - 3500 Hz (высокие форманты)
VOICE_FREQ_MIN = 85  # Ниже этого - только шум/грохот
VOICE_FREQ_MAX = 3500  # Выше этого - шипение/свист/музыка

# Spectral centroid range для голоса (Hz)
# Обычно голос имеет центроид в диапазоне 300-2500 Hz
CENTROID_MIN = 300
CENTROID_MAX = 2500

# Precision@K config
K_VALUES = [1, 2, 3, 5, 10, 20, 50, 100]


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
#                        SPECTRAL VOICE DETECTION
# =========================================================================================
def compute_voice_score(waveform_window):
    """
    🎯 Вычисляет "голосовость" окна на основе спектральных признаков

    Признаки голоса:
    1. Spectral centroid в диапазоне 300-2500 Hz
    2. Энергия сконцентрирована в голосовом диапазоне 85-3500 Hz
    3. Harmonic-to-Noise Ratio (периодичность)
    4. Spectral flatness низкая (не белый шум)
    """

    # FFT
    fft = torch.fft.rfft(waveform_window.squeeze())
    magnitude = fft.abs()
    freqs = torch.fft.rfftfreq(waveform_window.shape[1], 1 / TARGET_SR)

    # === 1. SPECTRAL CENTROID ===
    # Центр "массы" спектра
    total_magnitude = magnitude.sum()
    if total_magnitude < 1e-8:
        return 0.0  # Тишина

    centroid = (freqs * magnitude).sum() / total_magnitude
    centroid = centroid.item()

    # Скор для центроида (пик на 800-1500 Hz - типичный голос)
    if CENTROID_MIN <= centroid <= CENTROID_MAX:
        centroid_score = 1.0
        # Бонус если в "сладком" диапазоне
        if 600 <= centroid <= 1800:
            centroid_score = 1.2
    elif CENTROID_MIN - 200 <= centroid <= CENTROID_MAX + 1000:
        centroid_score = 0.5
    else:
        centroid_score = 0.1

    # === 2. VOICE BAND ENERGY RATIO ===
    # Какая доля энергии в голосовом диапазоне 85-3500 Hz
    voice_mask = (freqs >= VOICE_FREQ_MIN) & (freqs <= VOICE_FREQ_MAX)
    voice_energy = magnitude[voice_mask].pow(2).sum()
    total_energy = magnitude.pow(2).sum()

    voice_ratio = (voice_energy / (total_energy + 1e-8)).item()

    # Голос должен иметь >70% энергии в своём диапазоне
    if voice_ratio > 0.8:
        voice_ratio_score = 1.0
    elif voice_ratio > 0.6:
        voice_ratio_score = 0.7
    elif voice_ratio > 0.4:
        voice_ratio_score = 0.3
    else:
        voice_ratio_score = 0.1

    # === 3. SPECTRAL FLATNESS ===
    # Голос = тональный (низкая flatness)
    # Белый шум = высокая flatness
    eps = 1e-10
    geometric_mean = torch.exp(torch.log(magnitude + eps).mean())
    arithmetic_mean = magnitude.mean()
    flatness = (geometric_mean / (arithmetic_mean + eps)).item()

    # Низкая flatness = хорошо (тональный сигнал)
    if flatness < 0.1:
        flatness_score = 1.0
    elif flatness < 0.3:
        flatness_score = 0.7
    elif flatness < 0.5:
        flatness_score = 0.4
    else:
        flatness_score = 0.1  # Шум

    # === 4. PERIODICITY (через autocorrelation) ===
    # Голос = периодичный (pitch)
    # Шум = непериодичный

    # Простая autocorrelation через FFT
    # R(tau) = IFFT(|FFT(x)|^2)
    power_spectrum = fft.abs().pow(2)
    autocorr = torch.fft.irfft(power_spectrum)
    autocorr = autocorr / (autocorr[0] + 1e-8)  # Нормализация

    # Ищем пик в диапазоне pitch 85-400 Hz
    # tau = SR / freq
    min_lag = int(TARGET_SR / 400)  # 400 Hz
    max_lag = int(TARGET_SR / 85)  # 85 Hz

    if max_lag < len(autocorr):
        periodicity = autocorr[min_lag:max_lag].max().item()
    else:
        periodicity = 0.0

    # Высокая периодичность = голос
    if periodicity > 0.5:
        periodicity_score = 1.0
    elif periodicity > 0.3:
        periodicity_score = 0.6
    elif periodicity > 0.1:
        periodicity_score = 0.3
    else:
        periodicity_score = 0.1

    # === ФИНАЛЬНЫЙ СКОР ===
    # Взвешенная сумма признаков
    final_score = (
            0.35 * centroid_score +  # Центроид важен
            0.30 * voice_ratio_score +  # Энергия в голосовом диапазоне
            0.20 * flatness_score +  # Тональность
            0.15 * periodicity_score  # Периодичность
    )

    return final_score


def find_best_voice_window(waveform, target_seconds=5.0, hop_seconds=0.5):
    """
    🔍 Ищет окно target_seconds с максимальным "голосовым" скором
    """
    target_len = int(TARGET_SR * target_seconds)
    hop_len = int(TARGET_SR * hop_seconds)
    total_len = waveform.shape[1]

    if total_len <= target_len:
        # Файл короче target → возвращаем как есть
        return waveform, 0.0, 0.0

    best_score = -1
    best_start = 0
    best_start_seconds = 0.0

    # Скользящее окно
    num_windows = (total_len - target_len) // hop_len + 1

    for i in range(num_windows):
        start = i * hop_len

        # Проверка границ
        if start + target_len > total_len:
            start = total_len - target_len

        window = waveform[:, start:start + target_len]

        # Вычисляем голосовой скор
        score = compute_voice_score(window)

        if score > best_score:
            best_score = score
            best_start = start
            best_start_seconds = start / TARGET_SR

    best_window = waveform[:, best_start:best_start + target_len]
    duration_total = total_len / TARGET_SR

    return best_window, best_start_seconds, best_score


def bandpass_filter_voice(waveform):
    """
    🎚️ Bandpass фильтр: оставляем только голосовые частоты 85-3500 Hz
    Убирает:
    - Низкочастотный гул (<85 Hz)
    - Высокочастотное шипение (>3500 Hz)
    """
    # FFT
    fft = torch.fft.rfft(waveform)
    freqs = torch.fft.rfftfreq(waveform.shape[1], 1 / TARGET_SR)

    # Маска голосового диапазона
    voice_mask = (freqs >= VOICE_FREQ_MIN) & (freqs <= VOICE_FREQ_MAX)

    # Обнуляем частоты вне диапазона
    fft_filtered = fft.clone()
    fft_filtered[:, ~voice_mask] = 0

    # Обратное преобразование
    waveform_filtered = torch.fft.irfft(fft_filtered, n=waveform.shape[1])

    return waveform_filtered


def repeat_with_crossfade(waveform, target_len, overlap_ms=50):
    """
    Повторяет короткий файл с crossfade
    """
    original_len = waveform.shape[1]

    if original_len >= target_len:
        return waveform[:, :target_len]

    num_repeats = int(target_len / original_len) + 1
    overlap_frames = int(TARGET_SR * overlap_ms / 1000)
    overlap_frames = min(overlap_frames, original_len // 2)

    if overlap_frames == 0:
        return waveform.repeat(1, num_repeats)[:, :target_len]

    window = torch.hann_window(overlap_frames * 2, device=waveform.device)
    fade_out = window[:overlap_frames]
    fade_in = window[overlap_frames:]

    result = waveform

    for _ in range(num_repeats - 1):
        if result.shape[1] >= target_len:
            break

        tail = result[:, -overlap_frames:]
        head = waveform[:, :overlap_frames]
        cross = tail * fade_out + head * fade_in

        result = torch.cat([
            result[:, :-overlap_frames],
            cross,
            waveform[:, overlap_frames:]
        ], dim=1)

    return result[:, :target_len]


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


def preprocess_audio(waveform, filepath="unknown"):
    """
    🎯 УМНАЯ ОБРАБОТКА:

    1. Нормализация
    2. Bandpass фильтр (оставляем только 85-3500 Hz)
    3. Короткие (<5s) → repeat с crossfade
    4. Длинные (>5s) → ищем окно с максимальным spectral voice score
    """
    # Базовая нормализация
    waveform = waveform - waveform.mean()
    waveform = waveform / (waveform.abs().max() + 1e-6)

    # BANDPASS FILTER: убираем не-голосовые частоты
    waveform = bandpass_filter_voice(waveform)

    # Повторная нормализация после фильтра
    waveform = waveform / (waveform.abs().max() + 1e-6)

    target_len = int(TARGET_SR * TARGET_SECONDS)
    current_len = waveform.shape[1]
    duration = current_len / TARGET_SR

    # === КОРОТКИЕ: repeat с crossfade ===
    if current_len < target_len:
        waveform = repeat_with_crossfade(waveform, target_len, overlap_ms=CROSSFADE_MS)

    # === ДЛИННЫЕ: spectral voice detector ===
    elif current_len > target_len:
        waveform, best_start_sec, voice_score = find_best_voice_window(
            waveform,
            target_seconds=TARGET_SECONDS,
            hop_seconds=SEARCH_HOP_SECONDS
        )

        # DEBUG print
        print(f"   🎙️  Voice at {best_start_sec:.1f}s (score={voice_score:.2f}, total={duration:.1f}s)")

    # Финальная проверка
    assert waveform.shape[1] == target_len, \
        f"Length mismatch: {waveform.shape[1]} != {target_len}"

    return waveform.to(device)


def get_embedding(audio_path):
    waveform, sr = load_audio(audio_path)

    if waveform is None:
        return None, "load_error"

    if waveform.shape[1] < int(TARGET_SR * MIN_DURATION_MS / 1000):
        return None, "too_short"

    try:
        waveform = preprocess_audio(waveform, filepath=audio_path)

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

    data = []

    global_idx = 0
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
                global_idx += 1

    print(f"\n{'=' * 80}")
    print(f"✅ Loaded {len(data)} samples from {len(set([x[0] for x in data]))} speakers")
    print(f"{'=' * 80}")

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
            continue
        correct = 0
        for i in range(n):
            query_label = labels[i]
            neighbor_labels = labels[indices[i, :k]]
            matches = np.sum(neighbor_labels == query_label)
            correct += matches / k
        metrics[f"precision@{k}"] = correct / n

    return metrics


def evaluate_precision_at_k(data, k_values=[1, 5, 10]):
    print("\n" + "=" * 80)
    print("📊 PRECISION@K EVALUATION")
    print("=" * 80)

    speakers = [x[0] for x in data]
    embeddings = torch.stack([x[1] for x in data]).to(device)
    filepaths = [x[2] for x in data]

    unique_speakers = sorted(set(speakers))
    speaker_to_label = {spk: idx for idx, spk in enumerate(unique_speakers)}
    labels = np.array([speaker_to_label[spk] for spk in speakers])

    n = len(embeddings)
    max_k = max(k_values)

    if max_k >= n:
        k_values = [k for k in k_values if k < n]
        max_k = max(k_values) if k_values else 10

    print(f"Dataset size: {n} samples")
    print(f"Number of speakers: {len(unique_speakers)}")
    print(f"Computing similarity matrix...")

    similarity_matrix = torch.matmul(embeddings, embeddings.T).cpu().numpy()
    indices = np.zeros((n, max_k), dtype=np.int64)

    for i in tqdm(range(n), desc="Building index"):
        sims = similarity_matrix[i].copy()
        sims[i] = -np.inf
        top_k_indices = np.argsort(sims)[::-1][:max_k]
        indices[i] = top_k_indices

    metrics = precision_at_k_from_indices(indices, labels, ks=tuple(k_values))

    print(f"\n{'=' * 80}")
    print(f"📈 RESULTS")
    print(f"{'=' * 80}")
    for k in k_values:
        if f"precision@{k}" in metrics:
            precision = metrics[f"precision@{k}"] * 100
            bar = '█' * int(precision / 2) + '░' * (50 - int(precision / 2))
            print(f"{k:<10} {precision:>6.2f}%        {bar}")
    print(f"{'=' * 80}\n")

    # Save results
    rows = []
    for i, filepath in enumerate(filepaths):
        neighbor_str = ",".join(str(idx) for idx in indices[i, :max_k])
        rows.append({"filepath": filepath, "neighbours": neighbor_str})

    pd.DataFrame(rows).to_csv("submission.csv", index=False)
    np.save("labels.npy", labels)

    with open("metrics.json", "w") as f:
        json.dump({k: v * 100 for k, v in metrics.items()}, f, indent=2)

    print("💾 Saved: submission.csv, labels.npy, metrics.json")

    return metrics, indices, labels


# =========================================================================================
#                                MAIN
# =========================================================================================
def main():
    print("\n" + "=" * 80)
    print("🚀 SPEAKER RECOGNITION WITH SPECTRAL VOICE DETECTION")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Target length: {TARGET_SECONDS}s")
    print(f"Voice freq range: {VOICE_FREQ_MIN}-{VOICE_FREQ_MAX} Hz")
    print(f"Centroid range: {CENTROID_MIN}-{CENTROID_MAX} Hz")
    print("=" * 80)

    data = scan_dataset()

    if len(data) < 10:
        print("❌ Not enough data!")
        return

    evaluate_precision_at_k(data, k_values=K_VALUES)
    print("\n✅ DONE!")


if __name__ == "__main__":
    main()
