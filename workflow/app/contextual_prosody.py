"""對齊華語音節，在連續語音內微調各詞的音高、時長及停頓。"""

import difflib
import math
import re
from bisect import bisect_right
from functools import lru_cache

import numpy as np

from .runtime import RATE
from .speech_audio import rms_frames, spans
from .manuscript import normalize_text, pronunciation_tools
from .speech_selection import edit_distance


def parse_praat():
    import parselmouth
    from parselmouth.praat import call
    return parselmouth, call


@lru_cache(maxsize=256)
def spoken_units(text):
    style, pinyin, _ = pronunciation_tools()
    canonical = normalize_text(text).translate(str.maketrans("麽後", "么后"))
    canonical = re.sub(r"(\d+)", lambda match: {"19": "十九", "20": "二十", "100": "一百"}.get(
        match[0], match[0]), canonical)
    return tuple(pinyin(canonical, style=style.TONE3, neutral_tone_with_five=True, errors=list))


def diction_check(text, sensevoice, whisper):
    target = spoken_units(text)
    guesses = (spoken_units(sensevoice), spoken_units(whisper))
    locations = []
    for guess in guesses:
        differences = set()
        for op, a, b, _, _ in difflib.SequenceMatcher(None, target, guess, autojunk=False).get_opcodes():
            if op != "equal":
                differences.update(range(2 * a + 1, 2 * b, 2) if b > a else [2 * a])
        locations.append(differences)
    shared = sorted(locations[0] & locations[1])
    return {"shared": shared, "sensevoice": edit_distance(target, guesses[0]),
            "whisper": edit_distance(target, guesses[1])}


def diction_rank(check):
    return len(check["shared"]), check["sensevoice"] + check["whisper"]


def pitch_points(audio, rate, praat):
    parselmouth, _ = praat
    model = parselmouth.Sound(audio, sampling_frequency=rate).to_pitch_ac(
        time_step=.01, pitch_floor=65, pitch_ceiling=340
    )
    values = model.selected_array["frequency"]
    return model.xs()[values > 0], values[values > 0]


def align_transcript(text, result):
    _, tokens, timestamps = result
    reference = [(char, idx) for idx, original in enumerate(text) for char in normalize_text(original)]
    observed = [(char, stamp) for token, stamp in zip(tokens, timestamps, strict=True) for char in normalize_text(token)]
    expected = "".join(char for char, _ in reference)
    actual = "".join(char for char, _ in observed)
    pairs = difflib.SequenceMatcher(None, expected, actual, autojunk=False).get_matching_blocks()
    times = {i + offset: observed[j + offset][1] for i, j, size in pairs for offset in range(size)}
    return expected, reference, times


def interior_pauses(audio, text, alignment, reference):
    _, letters, times = alignment
    ordered = sorted(times, key=times.get)
    timestamps = [times[index] for index in ordered]
    levels = rms_frames(audio)
    decisions = []
    for first, last in spans(levels < .008):
        if first < 9 or last > len(levels) - 9 or last - first < 20:
            continue
        left, right = first / 100, last / 100
        index = bisect_right(timestamps, (left + right) / 2)
        if index == 0 or index == len(ordered):
            continue
        previous, following = ordered[index - 1:index + 1]
        if not 0 < following - previous <= 3 or left - timestamps[index - 1] > .34 or timestamps[index] - right > .34:
            continue
        before = text[:letters[previous][1] + 1]
        between = text[letters[previous][1] + 1:letters[following][1]]
        after = text[letters[following][1]:]
        if any(mark in between for mark in "。？！!?"):
            kind = "sentence"
            limit = reference["sentence_s"] * (1.24 if "？" in between else 1.04)
        elif before.endswith(("第一", "第二", "第三", "是")) and after.startswith(("是", "提", "同", "承", "必")):
            kind = "phrase"
            limit = 1.18 * reference["within_phrase_s"]
        elif any(mark in between for mark in "，、；：,;:—"):
            kind = "clause"
            limit = reference["clause_s"] * (1.16 if any(mark in between for mark in "；：—") else 1)
        else:
            kind = "phrase"
            limit = reference["within_phrase_s"]
        decisions.append({"start": float(left), "end": float(right), "target": float(limit), "kind": kind,
                          "before": before[-9:], "after": after[:9],
                          "cut": bool(right - left > limit + (.09 if kind == "sentence" else .065))})
    return decisions


def join_quiet_cuts(audio, gaps):
    cuts = []
    parts, cursor = [], 0
    margin = round(.006 * RATE)
    ramp = np.linspace(0, 1, margin, dtype=np.float32)
    for gap in gaps:
        if not gap["cut"]:
            continue
        keep = gap["target"] / 2
        left = round((gap["start"] + keep) * RATE)
        right = round((gap["end"] - keep) * RATE)
        parts.append(audio[cursor:left - margin])
        parts.append(audio[left - margin:left] * (1 - ramp) + audio[right:right + margin] * ramp)
        cursor = right + margin
        cuts.append({**gap, "removed_s": (right + margin - left) / RATE,
                     "cut_start": (left - margin) / RATE, "cut_stop": (right + margin) / RATE})
    return (np.concatenate((*parts, audio[cursor:])), cuts) if cuts else (audio, [])


def position_after_cuts(position, cuts):
    for cut in reversed(cuts):
        if position >= cut["cut_stop"]:
            position -= cut["removed_s"]
        elif position > cut["cut_start"]:
            position = cut["cut_start"]
    return position


def word_positions(text, alignment, duration, rules):
    expected, _, times = alignment
    positions = []
    for word, occurrence, semitone, stretch, db, role in rules:
        token = normalize_text(word)
        valid = [start for start in range(len(expected)) if expected.startswith(token, start)]
        if occurrence >= len(valid):
            continue
        first = valid[occurrence]
        last = first + len(token) - 1
        if any(index not in times for index in range(first, last + 1)):
            continue
        low, high = times[first], times[last]
        left = max(0, low - .12, (times.get(first - 1, low - .24) + low) / 2)
        right = min(duration, high + .19, (times.get(last + 1, high + .30) + high) / 2 + .015)
        if not .10 <= right - left <= .85:
            continue
        positions.append({"word": word, "occurrence": occurrence + 1, "start": left, "end": right,
                          "semitone": semitone, "stretch": stretch, "gain_db": db, "role": role})
    return sorted(positions, key=lambda row: row["start"])


def emphasize_word(audio, lo, hi, mark, reference, praat):
    parselmouth, call = praat
    left, right = max(0, round((lo - .13) * RATE)), min(len(audio), round((hi + .13) * RATE))
    raw = audio[left:right].copy()
    start, end = lo - left / RATE, hi - left / RATE
    sound = parselmouth.Sound(raw, sampling_frequency=RATE)
    manipulation = call(sound, "To Manipulation", .01, 65, 340)
    pitch = call(manipulation, "Extract pitch tier")
    count = int(call(pitch, "Get number of points"))
    points = [(call(pitch, "Get time from index", i), call(pitch, "Get value at index", i))
              for i in range(1, count + 1)]
    if sum(start <= time <= end for time, _ in points) < 3:
        return left, right, raw, False

    controls = [max(0., start - .04), start + .028, end - .026, min(sound.duration, end + .044)]
    control_times = [0.] + controls + [sound.duration]
    levels = [0., 0., 1., 1., 0., 0.]
    bound_low, _, bound_high = reference["pitch_hz"]
    call(pitch, "Remove points between", 0., sound.duration)
    for time, value in points:
        alpha = float(np.interp(time, control_times, levels))
        shift = mark["semitone"] * alpha
        target = value * 2 ** (shift / 12)
        if shift > 0:
            target = min(target, max(value, 1.18 * bound_high))
        elif shift < 0:
            target = max(target, min(value, .85 * bound_low))
        call(pitch, "Add point", time, target)
    call([manipulation, pitch], "Replace pitch tier")

    duration = call(manipulation, "Extract duration tier")
    for time, factor in zip(control_times, levels, strict=True):
        call(duration, "Add point", time, 1. + factor * (mark["stretch"] - 1.))
    call([manipulation, duration], "Replace duration tier")
    result = call(manipulation, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    fade = min(round(.028 * RATE), left // 2, (len(audio) - right) // 2, len(result) // 5)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        result[:fade] = raw[:fade] * (1. - ramp) + result[:fade] * ramp
        result[-fade:] = raw[-fade:] * ramp + result[-fade:] * (1. - ramp)
    stretched_controls = np.asarray(control_times) * (len(result) / len(raw))
    amplitude = np.interp(np.arange(len(result)) / RATE, stretched_controls, levels)
    result *= 10 ** (mark["gain_db"] * amplitude / 20)
    if not np.isfinite(result).all() or np.max(np.abs(result)) > 1.1:
        return left, right, raw, False
    return left, right, result, True


def apply_focus(audio, planned, cuts, reference, praat):
    output = audio
    accepted = []
    displacement, last_right = 0., -1
    for word in planned:
        a, b = [position_after_cuts(word[key], cuts) + displacement for key in ("start", "end")]
        if b - a < .10 or round((a - .13) * RATE) < last_right:
            continue
        left, right, patch, ok = emphasize_word(output, a, b, word, reference, praat)
        if ok:
            output = np.concatenate((output[:left], patch, output[right:]))
            displacement += (len(patch) - (right - left)) / RATE
            last_right = left + len(patch)
            accepted.append((word["word"], word["occurrence"]))
    return output, accepted


def syllable_groups(text, alignment, duration):
    """依詞界及標點將音節分成小組，保留各字在整句中的時間位置。"""
    expected, letters, times = alignment
    _, _, dictionary = pronunciation_tools()
    punctuation = "，、。；：？！,.;:!?—"
    words = []
    start = 0
    while start < len(expected):
        end = start + 1
        if expected[start].isascii():
            while end < len(expected) and expected[end].isascii() and letters[end][1] - letters[end - 1][1] <= 1:
                end += 1
        else:
            for size in (4, 3, 2):
                stop = start + size
                if stop <= len(expected) and expected[start:stop] in dictionary and not any(
                    mark in text[letters[start][1]:letters[stop - 1][1] + 1] for mark in punctuation
                ):
                    end = stop
                    break
        has_break = end == len(expected) or any(
            mark in text[letters[end - 1][1] + 1:letters[end][1]] for mark in punctuation)
        words.append((start, end, has_break))
        start = end

    groups = []
    first = 0
    for i, (start, end, has_break) in enumerate(words):
        next_end = words[i + 1][1] if i + 1 < len(words) else end
        if not has_break and end - first < 6 and not (end - first >= 4 and next_end - first > 6):
            continue
        spans = []
        for index in range(first, end):
            center = times.get(index)
            if center is None or expected[index].isascii():
                continue
            left = max(0., center - .12, (times.get(index - 1, center - .24) + center) / 2)
            right = min(duration, center + .20, (times.get(index + 1, center + .31) + center) / 2)
            if right - left >= .075:
                spans.append({"index": index, "char": text[letters[index][1]], "start": left, "end": right})
        if spans:
            groups.append({"text": text[letters[first][1]:letters[end - 1][1] + 1],
                           "phrase_end": has_break, "syllables": spans})
        first = end
    return groups


def shape_groups(audio, groups, reference, praat, protected=()):
    """調整過長、過短或銜接跳動的音節，保護已安排重音的詞。"""
    if not groups:
        return audio, []
    pitch_times, pitch_values = pitch_points(audio, RATE, praat)
    targets = []
    previous_f0 = None
    for group in groups:
        span = group["syllables"]
        local = pitch_values[(pitch_times >= span[0]["start"]) & (pitch_times < span[-1]["end"])]
        median_f0 = float(np.median(local)) if len(local) >= 5 else None
        durations = [row["end"] - row["start"] for row in span]
        typical = float(np.median(durations))
        group_shift = 0.
        if previous_f0 and median_f0:
            jump = 12 * math.log2(median_f0 / previous_f0)
            if abs(jump) > 2.6:
                group_shift = float(np.clip(-.13 * math.copysign(abs(jump) - 2.6, jump), -.38, .38))
        previous_f0 = None if group["phrase_end"] else median_f0
        choices = []
        for i, (syllable, length) in enumerate(zip(span, durations, strict=True)):
            if any(syllable["start"] < mark["end"] + .13 and syllable["end"] > mark["start"] - .13 for mark in protected):
                continue
            stretch = 1.
            if len(span) >= 3 and i < len(span) - 1 and length > .23 and length > 1.38 * typical:
                stretch = max(.90, 1. - .15 * (length / typical - 1.))
            elif len(span) >= 3 and .095 <= length < .66 * typical:
                stretch = 1.06
            semitone = group_shift if i < 2 else 0.
            if abs(stretch - 1.) >= .04 or abs(semitone) >= .20:
                choices.append({**syllable, "word": syllable["char"], "occurrence": syllable["index"] + 1,
                                "semitone": semitone, "stretch": stretch, "gain_db": 0.})
        if choices:
            targets.append(max(choices, key=lambda mark: abs(mark["stretch"] - 1.) * 4 + abs(mark["semitone"])))
    return apply_focus(audio, targets, [], reference, praat)
