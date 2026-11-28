"""從影片建立聲線。fit_profile 取出音軌、篩選同一講者，再儲存語者向量與節奏。"""

import math
import tempfile
from bisect import bisect_right
from pathlib import Path

import numpy as np
import soundfile as sf

from .runtime import (
    ASSETS, BASE_ID, SCHEMA, SOURCE_RATE, VAD, extract_audio, file_hash, load_json,
    progress, require_assets, save_json,
)
from .contextual_prosody import diction_check, parse_praat, pitch_points
from .speech_audio import spans


CLIP_SECONDS = 6


def find_speech(source):
    import sherpa_onnx as sherpa

    config = sherpa.VadModelConfig()
    config.sample_rate = SOURCE_RATE
    config.num_threads = 1
    config.silero_vad.model = str(VAD)
    config.silero_vad.threshold = 0.35
    config.silero_vad.min_speech_duration = 0.16
    config.silero_vad.min_silence_duration = 0.16
    config.silero_vad.max_speech_duration = 20
    detector = sherpa.VoiceActivityDetector(config, buffer_size_in_seconds=60)
    segments = []
    frame = config.silero_vad.window_size
    with sf.SoundFile(source) as reader:
        while (audio := reader.read(frame * 256, dtype="float32")).size:
            for pos in range(0, len(audio), frame):
                detector.accept_waveform(audio[pos:pos + frame])
                while not detector.empty():
                    segment = detector.front
                    segments.append((segment.start, segment.start + len(segment.samples)))
                    detector.pop()
        detector.flush()
        while not detector.empty():
            segment = detector.front
            segments.append((segment.start, segment.start + len(segment.samples)))
            detector.pop()
    return segments


def embed(source, clips, savedir):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    from torch.nn.functional import normalize

    weights = (ASSETS / "ecapa").as_posix()
    encoder = EncoderClassifier.from_hparams(
        source=weights, overrides={"pretrained_path": weights}, savedir=str(savedir),
        local_strategy=LocalStrategy.COPY, run_opts={"device": "cpu"},
    )
    batches = []
    with torch.inference_mode(), sf.SoundFile(source) as reader:
        for offset in range(0, len(clips), 8):
            sounds = [read_span(reader, clip["start_s"], clip["end_s"]) for clip in clips[offset:offset + 8]]
            width = CLIP_SECONDS * SOURCE_RATE
            wav = np.stack([np.pad(sound, (0, width - len(sound))) for sound in sounds])
            embeddings = encoder.encode_batch(torch.from_numpy(wav)).squeeze(1)
            batches.append(normalize(embeddings, dim=1))
            if offset % 64 == 0:
                progress.info("正在比對音色，已處理 %d/%d 段。", min(offset + 8, len(clips)), len(clips))
    return torch.cat(batches)


def candidate_windows(source, intervals, duration, speaker_at):
    begins = [start for start, _ in intervals]
    ends = [end for _, end in intervals]
    minutes = {}
    with sf.SoundFile(source) as audio:
        for start in range(0, math.ceil(duration), CLIP_SECONDS):
            first = start * SOURCE_RATE
            signal = audio.read(CLIP_SECONDS * SOURCE_RATE, dtype="float32")
            if len(signal) < 3 * SOURCE_RATE:
                continue
            last = first + len(signal)
            i = bisect_right(ends, first)
            j = bisect_right(begins, last - 1)
            voiced = sum(min(last, b) - max(first, a) for a, b in intervals[i:j]) / max(1, len(signal))
            if voiced < .54 or np.max(np.abs(signal)) < .001:
                continue
            levels = signal[:len(signal) // 320 * 320].reshape(-1, 320)
            db = 10 * np.log10(np.mean(levels**2, axis=1) + 1e-12)
            rms = float(np.sqrt(np.mean(signal**2)))
            if rms < .003 or rms > .44 or np.mean(np.abs(signal) > .997) > .015:
                continue
            quality = voiced + min(28., float(np.quantile(db, .90) - np.quantile(db, .12))) / 160
            selected = speaker_at is not None and start <= speaker_at < last / SOURCE_RATE
            row = {"start_s": start, "end_s": last / SOURCE_RATE, "quality": quality, "speaker_anchor": selected}
            minutes.setdefault(start // 60 if duration >= 360 else start, []).append(row)
    result = []
    for rows in minutes.values():
        result.extend(sorted(rows, key=lambda row: (row["speaker_anchor"], row["quality"]), reverse=True)[:2])
    return sorted(result, key=lambda row: row["start_s"])


def read_span(reader, start, end):
    reader.seek(round(start * SOURCE_RATE))
    return reader.read(round(end * SOURCE_RATE) - reader.tell(), dtype="float32")


def enroll_speaker(source, rows, scratch, verifier):
    """以 ECAPA 找出相近的講者，再用 WavLM 比對各片段前後的音色。"""
    import torch
    from .speech_selection import speaker_embeddings
    from torch.nn.functional import normalize

    if not rows:
        raise ValueError("音軌中沒有足夠清楚的語音可建立聲線。")
    vectors = embed(source, rows, savedir=scratch / "ecapa")
    seed = next((i for i, row in enumerate(rows) if row["speaker_anchor"]), None)
    if seed is None:
        similarities = vectors @ vectors.T
        near = (similarities >= .74).sum(dim=1)
        seed = int((near + .1 * similarities.median(dim=1).values).argmax())
    scores = vectors @ vectors[seed]
    high = [i for i in range(len(rows)) if scores[i] >= .74]
    if len(high) >= 12:
        floor = max(.77, float(torch.quantile(scores[high], .30)))
        shortlist = [i for i in high if scores[i] >= floor]
    else:
        shortlist = high or [seed]
    if len(shortlist) > 120:
        evenly_spaced = np.linspace(0, len(shortlist) - 1, 119, dtype=int)
        shortlist = sorted({shortlist[index] for index in evenly_spaced} | {seed})

    def fragments(indices):
        with sf.SoundFile(source) as reader:
            for i in indices:
                row = rows[i]
                wave = read_span(reader, row["start_s"], row["end_s"])
                for part, sound in enumerate((wave[:int(SOURCE_RATE * 3.3)], wave[-int(SOURCE_RATE * 3.3):])):
                    filename = scratch / f"voice_{i:04d}_{part}.wav"
                    sf.write(filename, sound, SOURCE_RATE)
                    yield filename

    utterances = speaker_embeddings(list(fragments(shortlist)), evaluator=verifier).reshape(len(shortlist), 2, -1)
    pivot = utterances[shortlist.index(seed)]
    if float(pivot[0] @ pivot[1]) < .68:
        raise ValueError("聲線參考片段前後差異太大。請用 --speaker-at 指向同一講者單獨說話的位置。")
    minimum = (utterances @ normalize(pivot.mean(dim=0), dim=0)).min(dim=1).values
    consistent = minimum >= .81
    if len(shortlist) >= 12 and int(consistent.sum()) >= 8:
        local_floor = max(.81, float(torch.quantile(minimum[consistent], .22)))
        consistent = minimum >= local_floor
    if not bool(consistent.any()):
        raise ValueError("無法確認目標講者一致。請選一段較乾淨的素材或用 --speaker-at 指定主講者。")
    admitted = [i for i, ok in zip(shortlist, consistent.tolist(), strict=True) if ok]
    guard = normalize(utterances[consistent].mean(dim=(0, 1)), dim=0)
    voice = normalize(vectors[admitted].mean(dim=0), dim=0)
    # 以通過篩選的原聲估計這位講者的音色門檻，之後讀稿時直接沿用。
    guard_scores = (utterances[consistent] @ guard).min(dim=1).values
    floor = float(np.clip(float(torch.quantile(guard_scores, .10)) - .105, .77, .86)) if len(admitted) >= 8 else .79
    selected = [{**rows[i], "similarity": float(score)}
                for i, score, ok in zip(shortlist, minimum.tolist(), consistent.tolist(), strict=True) if ok]
    progress.info("採用同一講者的 %d 段原聲。", len(admitted))
    return voice, guard, selected, floor, rows[seed]["start_s"]


def source_cadence(source, fitting):
    """量測原聲的音高分布與停頓秒數，作為此聲線的朗讀設定。"""
    praat = parse_praat()
    f0, pauses, energy = [], [], []
    with sf.SoundFile(source) as reader:
        for row in fitting:
            signal = read_span(reader, row["start_s"], row["end_s"])
            _, values = pitch_points(signal, SOURCE_RATE, praat)
            f0.extend(values)
            levels = np.sqrt(np.mean(signal[:len(signal) // 160 * 160].reshape(-1, 160) ** 2, axis=1))
            threshold = max(.002, float(np.quantile(levels, .9)) * .058)
            energy.extend(levels[levels > threshold])
            pauses.extend((last - first) / 100 for first, last in spans(levels < threshold)
                          if first > 8 and last < len(levels) - 8 and 8 <= last - first <= 75)
    short = [gap for gap in pauses if gap <= .28]
    inner = float(np.clip(np.median(short), .09, .155)) if short else .125
    weak = float(np.clip(np.quantile(pauses, .44), .13, .245)) if pauses else .19
    strong = float(np.clip(np.quantile(pauses, .69), weak + .07, .36)) if pauses else .28
    large = float(np.clip(np.quantile(pauses, .87), strong + .12, .60)) if pauses else .48
    return {"pitch_hz": np.quantile(f0, [.1, .5, .9]).tolist() if f0 else [90., 136., 205.],
            "voiced_pitch_frames": len(f0), "source_pause_samples": len(pauses),
            "within_phrase_s": inner, "clause_s": weak, "sentence_s": strong,
            "paragraph_s": large, "section_s": float(np.clip(large + .24, .63, .87)),
            "voiced_rms": float(np.median(energy))}


def select_prompt(source, intervals, fitting, seed_s, scratch, bundle):
    from .manuscript import normalize_text
    from .speech_selection import load_recognizer, load_transcriber, recognize, transcribe

    sensevoice = load_recognizer()
    whisper = load_transcriber()
    prompt = None
    reference = max(fitting, key=lambda item: (item["start_s"] == seed_s, item["similarity"], item["quality"]))
    ranked = sorted(fitting, key=lambda row: (row is reference, row["similarity"], row["quality"]), reverse=True)
    with sf.SoundFile(source) as reader:
        sf.write(bundle / "reference.wav", read_span(reader, reference["start_s"], reference["end_s"]), SOURCE_RATE)
        prompt_spans = []
        for row in ranked[:8]:
            for first, last in intervals:
                start, end = first / SOURCE_RATE - .08, last / SOURCE_RATE + .12
                if row["start_s"] <= start and end <= row["end_s"] and 1.65 <= end - start <= 4.8:
                    prompt_spans.append((row is reference, abs(end - start - 2.7), start, end))
        prompts = {}
        for rank, (_, _, start, end) in enumerate(sorted(prompt_spans, key=lambda item: (-item[0], item[1]))[:8]):
            filename = scratch / f"prompt_{rank}.wav"
            sf.write(filename, read_span(reader, start, end), SOURCE_RATE)
            prompts[filename] = (start, end)
        for file, text in zip(prompts, transcribe(list(prompts), evaluator=whisper) if prompts else [], strict=True):
            heard, _, _ = recognize(sensevoice, file)
            check = diction_check(text, heard, text)
            if 6 <= len(normalize_text(text)) <= 28 and check["sensevoice"] == 0:
                save_as = bundle / "prompt.wav"
                file.replace(save_as)
                start, end = prompts[file]
                prompt = {"file": save_as.name, "text": text.strip(), "start_s": start, "end_s": end}
                break

    return prompt


def load_profile(folder):
    if not (folder / "profile.json").is_file():
        raise ValueError(f"找不到已建立的聲線 {folder.name}，請先執行 fit。")
    profile = load_json(folder / "profile.json")
    if profile.get("schema") != SCHEMA or profile.get("base_model") != BASE_ID:
        raise ValueError(f"{folder} 的聲線格式與目前工作流不相容。")
    pace = profile.get("cadence", {})
    for key in ("within_phrase_s", "clause_s", "sentence_s", "paragraph_s", "section_s"):
        value = pace.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{folder.name} 的 cadence.{key} 必須是有效的非負秒數。")
    pitch = pace.get("pitch_hz", [])
    if (not isinstance(pitch, list) or len(pitch) != 3
            or any(not isinstance(hz, (int, float)) or not math.isfinite(hz) or hz <= 0 for hz in pitch)):
        raise ValueError(f"{folder.name} 的 cadence.pitch_hz 需要三個有效的音高值。")
    required = ["speaker_centroid.pt", "speaker_guard.pt", "reference.wav"]
    prompt = profile["prompt"]
    if prompt is not None:
        if not isinstance(prompt, dict) or prompt.get("file") != "prompt.wav" or not prompt.get("text"):
            raise ValueError(f"{folder.name} 的原聲提示設定不完整。")
        required.append("prompt.wav")
    for name in required:
        if not (folder / name).is_file():
            raise ValueError(f"聲線資料夾缺少 {folder / name}。請還原整份聲線資料夾。")
    return profile


def fit_profile(video, folder, audio_track, speaker_at, threads):
    """為一條音軌建立聲線，或沿用相同影片、音軌和講者時間的現有聲線。"""
    import torch
    from .speech_selection import load_speaker_evaluator

    require_assets(fit=True)
    video = video.resolve(strict=True)
    if not video.is_file():
        raise ValueError("影片參數必須是本機檔案。")
    stamp = video.stat()
    digest = file_hash(video)
    source = {"path": str(video), "sha256": digest, "audio_track": audio_track, "speaker_at_s": speaker_at}
    if folder.exists():
        cached = load_profile(folder)
        if all(cached["source"][key] == source[key] for key in ("sha256", "audio_track", "speaker_at_s")):
            progress.info("沿用已建立的聲線 %s", folder.name)
            return cached
        raise ValueError(f"聲線名稱 {folder.name} 已用於其他素材或講者設定，請使用新名稱。")
    torch.set_num_threads(threads)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fit-", dir=folder.parent) as temporary:
        scratch = Path(temporary)
        bundle = scratch / "profile"
        bundle.mkdir()
        audio = scratch / "source_16k.wav"
        progress.info("擷取 %s 的第 %d 條音軌。", video.name, audio_track + 1)
        extract_audio(video, audio_track, audio)
        new_stat = video.stat()
        if (stamp.st_size, stamp.st_mtime_ns) != (new_stat.st_size, new_stat.st_mtime_ns):
            raise ValueError("影片在處理途中被修改，請用完成儲存的影片重試。")
        duration = sf.info(audio).duration
        if duration < 3.0 or (speaker_at is not None and not 0 <= speaker_at < duration):
            raise ValueError("請提供至少 3 秒的影片音軌，且講者時間點須落在音軌範圍內。")
        intervals = find_speech(audio)
        progress.info("已掃描 %.1f 秒，找到 %d 段人聲活動。", duration, len(intervals))
        candidates = candidate_windows(audio, intervals, duration, speaker_at)
        if speaker_at is not None and not any(row["speaker_anchor"] for row in candidates):
            raise ValueError("該時間點所在片段的人聲不夠清楚。請指向另一處連續、單人說話的位置。")
        voice, guard, kept, floor, seed_s = enroll_speaker(audio, candidates, scratch, load_speaker_evaluator())
        pace = source_cadence(audio, kept)
        prompt = select_prompt(audio, intervals, kept, seed_s, scratch, bundle)
        torch.save(voice, bundle / "speaker_centroid.pt")
        torch.save(guard, bundle / "speaker_guard.pt")
        profile = {"schema": SCHEMA, "base_model": BASE_ID, "source": {**source, "duration_s": duration},
                   "voice_windows": len(kept), "fit_intervals": kept, "anchor_s": seed_s,
                   "source_voice_seconds": sum(row["end_s"] - row["start_s"] for row in kept),
                   "prompt": prompt, "cadence": pace, "voice_floor": floor}
        save_json(bundle / "profile.json", profile)
        bundle.rename(folder)
    progress.info("已建立聲線 %s，模型資料夾為 %s", folder.name, folder)
    return profile
