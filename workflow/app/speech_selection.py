"""用兩套轉寫核對原稿，並比對候選聲段與目標講者的音色，供合成時選句。"""

import math

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.nn.functional import normalize
from transformers import AutoFeatureExtractor, WavLMForXVector, WhisperForConditionalGeneration, WhisperProcessor

from .manuscript import normalize_text
from .runtime import ASSETS, SOURCE_RATE as SAMPLE_RATE


def audio_16k(path):
    signal, rate = sf.read(path, dtype="float32")
    if rate == SAMPLE_RATE:
        return signal
    divisor = math.gcd(rate, SAMPLE_RATE)
    return resample_poly(signal, SAMPLE_RATE // divisor, rate // divisor)


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(hypothesis, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def load_transcriber():
    folder = ASSETS / "asr"
    processor = WhisperProcessor.from_pretrained(folder, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(folder, local_files_only=True).eval()
    return processor, model


@torch.inference_mode()
def transcribe(paths, language="zh", *, evaluator=None):
    processor, model = evaluator if evaluator is not None else load_transcriber()
    output = []
    for start in range(0, len(paths), 4):
        signals = [audio_16k(path) for path in paths[start : start + 4]]
        batch = processor(signals, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        tokens = model.generate(
            batch.input_features,
            attention_mask=batch.attention_mask,
            language=language,
            task="transcribe",
            do_sample=False,
            num_beams=3,
            max_new_tokens=128,
        )
        output.extend(processor.batch_decode(tokens, skip_special_tokens=True))
        print(f"Whisper {len(output)}/{len(paths)}", flush=True)
    return output


def load_speaker_evaluator():
    folder = ASSETS / "wavlm"
    processor = AutoFeatureExtractor.from_pretrained(folder, local_files_only=True)
    model = WavLMForXVector.from_pretrained(folder, local_files_only=True).eval()
    return processor, model


@torch.inference_mode()
def speaker_embeddings(paths, evaluator=None):
    processor, model = evaluator if evaluator is not None else load_speaker_evaluator()
    embeddings = []
    for start in range(0, len(paths), 4):
        signals = [audio_16k(path) for path in paths[start : start + 4]]
        batch = processor(signals, sampling_rate=SAMPLE_RATE, padding=True, return_attention_mask=True, return_tensors="pt")
        embeddings.append(normalize(model(**batch).embeddings, dim=1))
        print(f"WavLM {min(start + 4, len(paths))}/{len(paths)}", flush=True)
    return torch.cat(embeddings)


def load_recognizer():
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(ASSETS / "sensevoice/model.int8.onnx"),
        tokens=str(ASSETS / "sensevoice/tokens.txt"),
        num_threads=3,
        language="zh",
        use_itn=False,
    )


def recognize(recognizer, path):
    stream = recognizer.create_stream()
    stream.accept_waveform(16_000, audio_16k(path))
    recognizer.decode_stream(stream)
    result = stream.result
    return result.text, list(result.tokens), list(result.timestamps)


def read_mono(path):
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio at {path}")
    return audio, rate


def window_paths(path, folder, key, window=3.2, hop=1.6):
    audio, rate = read_mono(path)
    width, stride = round(window * rate), round(hop * rate)
    starts = list(range(0, max(1, audio.size - width + 1), stride))
    if audio.size > width and audio.size - width - starts[-1] >= rate // 5:
        starts.append(audio.size - width)
    result = []
    for index, start in enumerate(starts):
        data = audio[start : start + width]
        if np.sqrt(np.mean(data**2)) <= 0.001:
            continue
        file = folder / f"{key}_{index:02d}.wav"
        sf.write(file, data, rate)
        result.append(file)
    return result


def score_candidates(items, recognizer, verifier, anchor, *, work_directory):
    """為本輪候選計算用字差異與各短窗的音色分數，供朗讀流程即時選句。"""
    if not items:
        return
    windows_directory = work_directory / "candidate_windows"
    windows_directory.mkdir(exist_ok=True)
    all_windows = []
    window_counts = []
    for item in items:
        file = work_directory / item["file"]
        windows = window_paths(file, windows_directory, file.stem)
        if not windows:
            raise ValueError(f"合成的第 {item['id']} 段沒有可辨識的人聲。")
        window_counts.append(len(windows))
        all_windows.extend(windows)
        observed, _, _ = recognize(recognizer, file)
        item.update(asr=observed, edits=edit_distance(normalize_text(item["text"]), normalize_text(observed)))
    embeds = speaker_embeddings(all_windows, evaluator=verifier)
    scores = (embeds @ anchor).tolist()
    first = 0
    for item, count in zip(items, window_counts, strict=True):
        last = first + count
        item["voice_scores"] = scores[first:last]
        first = last
