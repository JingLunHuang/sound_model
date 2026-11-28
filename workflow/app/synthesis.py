"""載入台灣藍雀共用底座，以指定的語者向量及原聲提示合成每批句子。"""

import math
import time

import numpy as np
from bluemagpie import BlueMagpieModel
from bluemagpie.serving import BlueMagpieEngine, EngineConfig, Request
from transformers import PreTrainedTokenizerFast

from .runtime import ASSETS


def load_model(device):
    base = ASSETS / "base"
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(base / "tokenizer.json"))
    keep_checkpoint_precision = device == "cpu"
    model = BlueMagpieModel.from_local(str(base), tokenizer=tokenizer, training=keep_checkpoint_precision, device=device)
    if keep_checkpoint_precision:
        model.config.dtype = "float32"
    return model.eval().requires_grad_(False)


def render_batch(model, sentences, voice, seeds, *, guidance=2.0, minimum_per_char=0.0, short_guidance=None, prompts=None):
    engine = BlueMagpieEngine(model, EngineConfig(max_num_seqs=len(sentences), max_model_len=384))
    step_seconds = model.patch_size * model._decode_chunk_size / model.sample_rate
    if prompts is None:
        prompts = [("", "")] * len(sentences)
    for sentence, seed, (prompt_text, prompt_file) in zip(sentences, seeds, prompts, strict=True):
        spoken_chars = sum(char.isalnum() for char in sentence)
        max_steps = min(240, max(18, math.ceil(spoken_chars / 3.2 / step_seconds) + 3))
        min_steps = min(max_steps - 2, max(2, math.floor(spoken_chars * minimum_per_char / step_seconds) - 2))
        sentence_guidance = short_guidance if short_guidance is not None and spoken_chars <= 6 else guidance
        engine.add_request(Request(target_text=sentence, speaker_centroid=voice, seed=seed, min_len=min_steps,
                                   max_len=max_steps, cfg_value=sentence_guidance, prompt_text=prompt_text,
                                   prompt_wav_path=prompt_file))
    start = time.perf_counter()
    outputs = engine.run()
    elapsed = time.perf_counter() - start
    audio = [output.audio.float().numpy().reshape(-1) for output in outputs]
    for samples, seed in zip(audio, seeds, strict=True):
        if samples.size == 0 or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-5:
            raise ValueError(f"Model returned invalid audio for seed {seed}")
    return audio, elapsed
