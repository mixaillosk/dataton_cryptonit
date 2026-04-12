# coding: utf-8
"""
                TEST INFERENCE SCRIPT (Unlabelled Data)
                Input: test_public.csv
                Output: submission.csv с индексами ближайших соседей
==========================================================================================
"""
import os
import sys

# ========== WINDOWS FIX & K2 BLOCKER ==========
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

try:
    torch._dynamo.config.suppress_errors = True
except:
    pass

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"🔥 Using device: {device}")

# =========================================================================================
# CONFIGURATION
# =========================================================================================
TARGET_SR = 16000
MIN_DURATION_MS = 300
TARGET_DURATION_SEC = 4.0
BATCH_SIZE = 16

# 📂 ПУТИ К ДАННЫМ
TEST_CSV_PATH = "data/test_public.csv"
DATA_ROOT = "data"  # Файлы лежат в data/test_public/...

# 🎯 ПАРАМЕТРЫ ВЫВОДА
K_VALUES = [1, 2, 3, 5, 10, 20, 50, 100]
MAX_K = max(K_VALUES)
SIMILARITY_METRIC = "cosine"  # Для неразмеченных данных используется Cosine

# =========================================================================================
# MODEL LOADER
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
# AUDIO PROCESSING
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
    except Exception:
        return None, None

def pad_audio_to_duration(waveform, target_duration_sec, sample_rate):
    target_samples = int(target_duration_sec * sample_rate)
    current_samples = waveform.shape[1]
    if current_samples >= target_samples:
        return waveform
    num_repeats = int(np.ceil(target_samples / current_samples))
    repeated = waveform.repeat(1, num_repeats)
    return repeated[:, :target_samples]

def preprocess_audio(waveform):
    waveform = waveform - waveform.mean()
    waveform = waveform / (waveform.abs().max() + 1e-6)
    return waveform.to(device)

def get_embedding(audio_path):
    waveform, sr = load_audio(audio_path)
    if waveform is None:
        return None, "load_error"
    
    min_samples = int(TARGET_SR * MIN_DURATION_MS / 1000)
    if waveform.shape[1] < min_samples:
        return None, "too_short"
        
    try:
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
# DATASET LOADER & PATH RESOLUTION
# =========================================================================================
def load_test_files(csv_path, data_root="data"):
    print(f"\n📖 Reading {csv_path}...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ {csv_path} not found in current directory!")

    df = pd.read_csv(csv_path)
    # Берём первый столбец (независимо от наличия заголовка)
    rel_paths = df.iloc[:, 0].tolist()
    
    # Формируем полные пути: data/test_public/000000.flac
    full_paths = [os.path.join(data_root, p) for p in rel_paths]
    
    # Проверка существования (опционально, но полезно для отладки)
    missing = [p for p in full_paths if not os.path.exists(p)]
    if missing:
        print(f"⚠️ Warning: {len(missing)} files not found. Check DATA_ROOT or CSV paths.")
        for m in missing[:3]:
            print(f"   - {m}")
            
    print(f"✅ Found {len(full_paths)} test files")
    return full_paths, rel_paths  # Возвращаем полные пути для загрузки и относительные для submission

# =========================================================================================
# EMBEDDING EXTRACTION & NEIGHBOR SEARCH
# =========================================================================================
def extract_and_find_neighbors(full_paths, rel_paths, k=MAX_K, metric="cosine", batch_size=BATCH_SIZE):

    print("\n🔍 Extracting embeddings (batched)...")

    ecapa = ModelLoader.get_ecapa()

    if ecapa is None:

        raise ValueError("❌ Model not loaded!")



    embeddings_list = []

    valid_indices = []

    batch_wavs = []      # Список тензоров (T,)

    batch_indices = []   # Глобальные индексы файлов в батче



    min_samples = int(TARGET_SR * MIN_DURATION_MS / 1000)



    for global_idx, path in enumerate(tqdm(full_paths, desc="Loading & batching audio")):

        wav, sr = load_audio(path)

        if wav is None:

            continue

            

        wav = wav.squeeze(0)  # (1, T) -> (T,)

        if wav.shape[0] < min_samples:

            continue

            

        # Дополнение до целевой длительности

        duration_sec = wav.shape[0] / TARGET_SR

        if duration_sec < TARGET_DURATION_SEC:

            wav = pad_audio_to_duration(wav.unsqueeze(0), TARGET_DURATION_SEC, TARGET_SR).squeeze(0)

            

        # Предобработка (нормализация) на CPU

        wav = wav - wav.mean()

        wav = wav / (wav.abs().max() + 1e-6)

        

        batch_wavs.append(wav)

        batch_indices.append(global_idx)



        # Обработка полного батча

        if len(batch_wavs) >= batch_size:

            # Паддинг до максимальной длины в батче

            padded = torch.nn.utils.rnn.pad_sequence(batch_wavs, batch_first=True, padding_value=0.0).to(device)

            with torch.no_grad():

                embs = ecapa.encode_batch(padded)  # (batch, 1, embed_dim)

            embs = embs.squeeze(1)

            embs = F.normalize(embs, dim=-1)

            

            embeddings_list.extend(embs.cpu().unbind(0))

            valid_indices.extend(batch_indices)

            batch_wavs.clear()

            batch_indices.clear()



    # Обработка остатка

    if batch_wavs:

        padded = torch.nn.utils.rnn.pad_sequence(batch_wavs, batch_first=True, padding_value=0.0).to(device)

        with torch.no_grad():

            embs = ecapa.encode_batch(padded)

        embs = embs.squeeze(1)

        embs = F.normalize(embs, dim=-1)

        embeddings_list.extend(embs.cpu().unbind(0))

        valid_indices.extend(batch_indices)



    if len(embeddings_list) == 0:

        raise ValueError("❌ No valid embeddings extracted!")



    embeddings = torch.stack(embeddings_list)

    n = len(embeddings)

    print(f"✅ Extracted {n} embeddings.")

    

    actual_k = min(k, n - 1)

    if actual_k < k:

        print(f"⚠️ Adjusting K from {k} to {actual_k}")

        

    print(f"📐 Computing {metric} similarity matrix...")

    sim_matrix = torch.matmul(embeddings, embeddings.T).cpu().numpy()

    

    print(f"🔎 Finding top-{actual_k} neighbors...")

    indices_map = np.zeros((n, actual_k), dtype=np.int64)

    for i in tqdm(range(n), desc="Sorting neighbors"):

        sims = sim_matrix[i].copy()

        sims[i] = -np.inf

        indices_map[i] = np.argsort(sims)[::-1][:actual_k]

        

    return indices_map, valid_indices, actual_k
# =========================================================================================
# SUBMISSION OUTPUT
# =========================================================================================
def save_submission(indices_map, valid_indices, rel_paths, original_k):
    print("\n💾 Generating submission.csv...")
    rows = []
    for global_idx in range(len(rel_paths)):
        if global_idx in valid_indices:
            # Находим локальный индекс в валидном списке
            local_idx = valid_indices.index(global_idx)
            neighbors = ",".join(str(valid_indices[n_idx]) for n_idx in indices_map[local_idx, :original_k])
        else:
            neighbors = ""  # Или можно оставить пустым/заполнить нулями, если требуется форматом
            
        rows.append({
            "filepath": rel_paths[global_idx],
            "neighbours": neighbors
        })
        
    df = pd.DataFrame(rows)
    df.to_csv("submission.csv", index=False)
    print(f"✅ submission.csv saved with {len(df)} rows")

# =========================================================================================
# MAIN
# =========================================================================================
def main():
    print("\n" + "=" * 80)
    print("🚀 SPEAKER RECOGNITION - TEST INFERENCE")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Test CSV: {TEST_CSV_PATH}")
    print(f"Data Root: {DATA_ROOT}")
    print(f"Similarity: {SIMILARITY_METRIC}")
    print(f"K values: {K_VALUES}")
    print("=" * 80)

    # 1. Загрузка путей
    full_paths, rel_paths = load_test_files(TEST_CSV_PATH, DATA_ROOT)

    # 2. Инференс и поиск соседей
    indices_map, valid_indices, computed_k = extract_and_find_neighbors(
        full_paths, rel_paths, 
        k=MAX_K, 
        metric=SIMILARITY_METRIC, 
        batch_size=BATCH_SIZE  # 🆕 Передаём размер батча
    )

    # 3. Сохранение результата
    save_submission(indices_map, valid_indices, rel_paths, min(MAX_K, computed_k))

    print("\n" + "=" * 80)
    print("✅ INFERENCE COMPLETE!")
    print("=" * 80)
    print("📄 Check 'submission.csv' in the current directory.")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
