"""以同一聲線合成、校對並重讀有疑點的句段，再調整波形、輸出完整旁白。"""

import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from .runtime import RATE, progress
from .manuscript import continuation_gap, normalize_text, split_retry
# 舊版使用者可繼續從 app.narration 匯入講稿規則。
from .manuscript import (
    HAN_RUN, PUNCTUATION, SENTENCE, STOP_WORDS, WEAK, format_script, group_paragraph,
    last_mark, lexical_tokenizer, long_row_parts, plan_focus, prepare_groups,
    pronunciation_tools, spoken_length,
)
from .contextual_prosody import (
    align_transcript, apply_focus, diction_check, diction_rank, interior_pauses, join_quiet_cuts,
    parse_praat, shape_groups, syllable_groups, word_positions,
)
from .speech_audio import edges, rms_frames, trim_edges
from .speech_selection import (
    edit_distance, load_recognizer, load_speaker_evaluator, load_transcriber,
    recognize, score_candidates, transcribe,
)


class Narrator:
    """同一篇稿件共用同一位講者的語者向量、原聲提示及節奏設定。"""
    def __init__(self, bundle, profile, work, device, threads):
        import torch

        torch.set_num_threads(threads)
        self.work = work
        work.mkdir(exist_ok=True)
        self.reference = profile["cadence"]
        self.floor = profile["voice_floor"]
        self.voice = torch.load(bundle / "speaker_centroid.pt", weights_only=True, map_location="cpu")
        self.guard = torch.load(bundle / "speaker_guard.pt", weights_only=True, map_location="cpu")
        ref = profile["prompt"]
        self.prompt = (ref["text"], str(bundle / ref["file"])) if ref else ("", "")
        self.sensevoice = load_recognizer()
        self.whisper = load_transcriber()
        self.verifier = load_speaker_evaluator()
        self.praat = parse_praat()
        self.device = device
        self.model = None

    def audit(self, items):
        if not items:
            return
        score_candidates(items, self.sensevoice, self.verifier, self.guard, work_directory=self.work)
        texts = transcribe([self.work / item["file"] for item in items], evaluator=self.whisper)
        for item, whisper in zip(items, texts, strict=True):
            expected = normalize_text(item["text"])
            heard = (normalize_text(item["asr"]), normalize_text(whisper))
            prompt = normalize_text(self.prompt[0]) if self.prompt[0] else ""
            leak = bool(len(prompt) >= 6 and any(words.count(prompt) > expected.count(prompt) for words in heard))
            item.update(whisper_edits=edit_distance(expected, heard[1]), prompt_leak=leak,
                        diction=diction_check(item["text"], item["asr"], whisper))

    def rank(self, item):
        voice = min(item["voice_scores"])
        return (item["prompt_leak"], voice < self.floor, *diction_rank(item["diction"]),
                item["edits"] + item["whisper_edits"], -voice)

    def render_takes(self, groups, take):
        from .synthesis import load_model, render_batch

        if self.model is None:
            self.model = load_model(self.device)
        variants = []
        ordered = sorted(groups, key=lambda group: group["chars"])
        for start in range(0, len(ordered), 6):
            batch = ordered[start:start + 6]
            inputs = []
            for group in batch:
                line = re.sub(r"(第[一二三四五六七八九十]+)[，,]\s*是", r"\1是", group["text"])
                line = re.sub(r"(前提是)[，,]\s*", r"\1", line)
                if take != 1:
                    line = line.replace("——", "，").replace("「", "").replace("」", "")
                parts = split_retry({**group, "text": line}) if take == 3 else [line]
                if normalize_text("".join(parts)) != normalize_text(group["text"]):
                    raise ValueError("合成提示與講稿字詞不一致。")
                inputs.extend((group["id"], part_index, phrase) for part_index, phrase in enumerate(parts))
            waveforms, elapsed = render_batch(self.model, [line for _, _, line in inputs], self.voice,
                                              [301000 + 33000 * take + 2 * index + part for index, part, _ in inputs],
                                              guidance=2.20 if take == 1 else 2.46, minimum_per_char=.12,
                                              prompts=[self.prompt] * len(inputs))
            sounds = defaultdict(list)
            for (group_id, _, _), wave in zip(inputs, waveforms, strict=True):
                if self.model.sample_rate != RATE:
                    raise ValueError("合成底座的取樣率與工作流不相容。")
                sounds[group_id].append(trim_edges(wave)[0])
            for group in batch:
                index = group["id"]
                waves = sounds[index]
                wave = waves[0] if len(waves) == 1 else np.concatenate((waves[0], np.zeros(round(RATE * .09)), waves[1]))
                file = f"take_{take}_{index:04d}.wav"
                sf.write(self.work / file, wave, RATE)
                variants.append({"id": index, "text": group["text"], "file": file})
            progress.info("合成第 %d 輪，完成 %d/%d 段，這批耗時 %.1f 秒。", take, start + len(batch), len(ordered), elapsed)
        self.audit(variants)
        return {item["id"]: item for item in variants}

    def speak_groups(self, groups):
        """先合成原稿，只有辨識或音色有疑點的句子才重新朗讀。"""
        selected = self.render_takes(groups, 1)
        for take in (2, 3):
            flagged = []
            for group in groups:
                row = selected[group["id"]]
                shared, difference = diction_rank(row["diction"])
                if row["prompt_leak"] or min(row["voice_scores"]) < self.floor or shared or difference > 2:
                    flagged.append(group)
            if not flagged:
                break
            progress.info("正在重讀需要核對的 %d 段。", len(flagged))
            for index, row in self.render_takes(flagged, take).items():
                if self.rank(row) < self.rank(selected[index]):
                    selected[index] = row
        if any(row["prompt_leak"] for row in selected.values()):
            raise ValueError("有片段的轉寫含有多出的原聲提示詞。請縮短該段或換一份聲線參考。")
        return self.master(groups, selected)

    def master(self, groups, selected):
        revised, changed = {}, []
        for group in groups:
            index, text = group["id"], group["text"]
            raw = selected[index]
            wave, rate = sf.read(self.work / raw["file"], dtype="float32")
            alignment = align_transcript(text, recognize(self.sensevoice, self.work / raw["file"]))
            gaps = interior_pauses(wave, text, alignment, self.reference)
            timed, cuts = join_quiet_cuts(wave, gaps)
            marks = word_positions(text, alignment, len(wave) / rate, group["focus"])
            shaped, applied = apply_focus(timed, marks, cuts, self.reference, self.praat)
            file = f"master_{index:04d}.wav"
            path = self.work / file
            aligned = alignment
            if cuts or applied:
                sf.write(path, shaped * min(1., .97 / max(np.max(np.abs(shaped)), 1e-8)), RATE)
                aligned = align_transcript(text, recognize(self.sensevoice, path))
            groups_of_sound = syllable_groups(text, aligned, len(shaped) / RATE)
            protected = word_positions(text, aligned, len(shaped) / RATE, group["focus"])
            polished, adjusted = shape_groups(shaped, groups_of_sound, self.reference, self.praat, protected)
            result = dict(raw)
            if cuts or applied or adjusted:
                sf.write(path, polished * min(1., .97 / max(np.max(np.abs(polished)), 1e-8)), RATE)
                result["file"] = file
                changed.append(result)
            revised[index] = result

        self.audit(changed)
        for group in groups:
            index = group["id"]
            raw, master = selected[index], revised[index]
            if (master["prompt_leak"] or diction_rank(master["diction"]) > diction_rank(raw["diction"])
                    or (min(master["voice_scores"]) < self.floor <= min(raw["voice_scores"]))):
                revised[index] = raw
        return revised

    def ease_continuation(self, groups, mastered):
        pending = []
        for group in groups:
            index, text = group["id"], group["text"]
            base = mastered[index]
            path = self.work / base["file"]
            audio, _ = sf.read(path, dtype="float32")
            alignment = align_transcript(text, recognize(self.sensevoice, path))
            candidates = []
            for gap in interior_pauses(audio, text, alignment, self.reference):
                length = gap["end"] - gap["start"]
                if length < .235 or gap["kind"] == "sentence":
                    continue
                pivot = gap["after"].startswith(("但", "然而", "因此", "所以", "而是"))
                if gap["kind"] == "phrase":
                    target = .86 * self.reference["within_phrase_s"]
                else:
                    target = gap["target"] * (.91 if pivot else .78)
                if length - target >= .05:
                    candidates.append({**gap, "target": float(target), "cut": True})
            tuned, cuts = join_quiet_cuts(audio, candidates)
            if not cuts:
                continue
            file = f"continuation_{index:04d}.wav"
            sf.write(self.work / file, tuned, RATE)
            pending.append({**base, "file": file})

        self.audit(pending)
        accepted = dict(mastered)
        for candidate in pending:
            index = candidate["id"]
            original = mastered[index]
            word_error = candidate["edits"] + candidate["whisper_edits"]
            cap = original["edits"] + original["whisper_edits"]
            if (not candidate["prompt_leak"] and diction_rank(candidate["diction"]) <= diction_rank(original["diction"])
                    and word_error <= cap and min(candidate["voice_scores"]) >= min(self.floor, min(original["voice_scores"]))):
                accepted[index] = candidate
        return accepted


def assemble(groups, versions, cadence, folder):
    parts = [np.zeros(RATE // 8, dtype=np.float32)]
    signals = [sf.read(folder / versions[group["id"]]["file"], dtype="float32")[0] for group in groups]
    levels = [float(np.quantile(rms_frames(signal), .78)) for signal in signals]
    center = float(np.median(levels))
    for index, (group, wave, level) in enumerate(zip(groups, signals, levels, strict=True)):
        gain = min(float(np.clip(np.sqrt(center / max(level, 1e-6)), .88, 1.13)),
                   .891 / max(float(np.abs(wave).max()), 1e-6))
        wave = wave * gain
        if index + 1 < len(groups):
            target = continuation_gap(group, groups[index + 1], cadence)
            head, tail = edges(signals[index + 1])[0], edges(wave)[1]
            pause = max(.012, target - head - tail)
        else:
            pause = .25
        silence = np.zeros(round(pause * RATE), dtype=np.float32)
        parts.extend((wave, silence))
    return np.concatenate(parts)


def speak(bundle, profile, groups, destination, device, threads):
    """在暫存目錄內選句及調整韻律，完成後只交付一份「旁白.wav」。"""
    progress.info("正在用「%s」朗讀，共 %d 段。", bundle.name, len(groups))
    with tempfile.TemporaryDirectory(prefix=".work-", dir=destination) as temporary:
        work = Path(temporary)
        narrator = Narrator(bundle, profile, work, device, threads)
        mastered = narrator.speak_groups(groups)
        selected = narrator.ease_continuation(groups, mastered)
        waveform = assemble(groups, selected, narrator.reference, work)
        pending = work / "narration.wav"
        sf.write(pending, waveform, RATE, subtype="PCM_16")
        pending.replace(destination / "旁白.wav")
    progress.info("已完成 %.1f 秒旁白，檔案位於 %s", len(waveform) / RATE, destination / "旁白.wav")
