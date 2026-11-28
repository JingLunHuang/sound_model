"""量測波形音量、切除首尾空白，並平滑音段邊界。"""

import numpy as np

from .runtime import RATE
# 保留舊版的文字分段匯入位置。
from .manuscript import group_paragraph, split_retry


def rms_frames(audio):
    frame = RATE // 100
    audio = audio[:len(audio) // frame * frame]
    return np.sqrt(np.mean(audio.reshape(-1, frame) ** 2, axis=1))


def spans(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(changes[::2], changes[1::2], strict=True)


def fade_edges(audio, milliseconds=8):
    audio = audio.copy()
    size = min(len(audio) // 2, round(RATE * milliseconds / 1000))
    if size:
        ramp = np.linspace(0, 1, size, dtype=np.float32)
        audio[:size] *= ramp
        audio[-size:] *= ramp[::-1]
    return audio


def trim_edges(audio):
    levels = rms_frames(audio)
    active = np.flatnonzero(levels > max(0.0015, float(np.quantile(levels, 0.90)) * 0.032))
    if not active.size:
        raise ValueError("No active speech in the selected take")
    leading_frames, trailing_frames = 4, 7
    left = max(0, active[0] - leading_frames)
    right = min(len(audio), (active[-1] + 1 + trailing_frames) * (RATE // 100))
    return fade_edges(audio[left * (RATE // 100):right]), (
        (active[0] - left) / 100, (right / RATE - (active[-1] + 1) / 100),
    )


def edges(audio):
    level = rms_frames(audio)
    active = np.flatnonzero(level >= .008)
    if not len(active):
        raise ValueError("No activity in the selected phrase")
    return active[0] / 100, (len(level) - active[-1] - 1) / 100
