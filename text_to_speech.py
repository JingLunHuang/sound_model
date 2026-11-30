"""Convert input text to a WAV file with the bundled BlueMagpie TTS model."""

from __future__ import annotations

import argparse
import sys
import re
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import PreTrainedTokenizerFast

from bluemagpie import BlueMagpieModel


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "voice_model" / "base"
DEFAULT_VOICE = (
    PROJECT_ROOT / "workflow" / "profiles" / "Agent主講者" / "speaker_centroid.pt"
)


def split_text(text: str, limit: int = 80) -> list[str]:
    """Keep punctuation, and cap each model request to a manageable length."""
    pieces = re.findall(r'[^。！？!?\n]+[。！？!?\n]*|[。！？!?\n]+', text)
    return [piece[i:i + limit].strip() for piece in pieces
            for i in range(0, len(piece), limit) if piece[i:i + limit].strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="將輸入文字轉成 48 kHz WAV 語音檔。"
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="要朗讀的文字；省略時會顯示互動輸入提示。",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=PROJECT_ROOT / "output.wav",
        help="輸出 WAV 路徑（預設：專案根目錄的 output.wav）。",
    )
    parser.add_argument("--text-file", type=Path, help="讀取 UTF-8 文字檔（與直接文字擇一）。")
    parser.add_argument("--prompt-profile", type=Path, help="使用此 profile.json 的原聲提示逐字稿及音檔。")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="BlueMagpie 模型資料夾。",
    )
    parser.add_argument(
        "--voice",
        type=Path,
        default=DEFAULT_VOICE,
        help="speaker centroid .pt 檔。",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="停用既有 speaker centroid，改用模型預設聲線。",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="推論裝置（預設：auto）。",
    )
    parser.add_argument("--seed", type=int, default=42, help="隨機種子。")
    parser.add_argument(
        "--cfg",
        type=float,
        default=2.0,
        help="聲音條件引導強度（預設：2.0）。",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="擴散取樣步數；越高通常越慢（預設：10）。",
    )
    return parser.parse_args()


def choose_device(requested: str) -> str:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("這個 Python 環境沒有可用的 CUDA。請改用 --device cpu。")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def require_model_files(model_dir: Path) -> None:
    required = (
        "config.json",
        "tokenizer.json",
        "pytorch_model.bin",
        "audiovae.pth",
    )
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"模型資料夾缺少必要檔案：{', '.join(missing)}\n位置：{model_dir}"
        )


def main() -> int:
    args = parse_args()
    if args.text_file and args.text is not None:
        raise ValueError("請選擇直接文字或 --text-file，不能同時使用。")
    text = args.text_file.read_text(encoding="utf-8-sig") if args.text_file else (
        args.text if args.text is not None else input("請輸入要產生語音的文字：").strip())
    if not text.strip():
        raise ValueError("輸入文字不可為空。")

    model_dir = args.model_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    voice_path = None if args.no_voice else args.voice.expanduser().resolve()
    require_model_files(model_dir)
    device = choose_device(args.device)
    prompt_kwargs = {}
    if args.prompt_profile:
        profile_path = args.prompt_profile.resolve()
        ref = json.loads(profile_path.read_text(encoding='utf-8-sig')).get('prompt')
        if not isinstance(ref, dict) or not isinstance(ref.get('text'), str) or not ref['text'].strip() or not ref.get('file'):
            raise ValueError('講者設定缺少原聲提示文字或音檔。')
        prompt_audio = (profile_path.parent / ref['file']).resolve()
        prompt_audio.relative_to(profile_path.parent)
        if not prompt_audio.is_file():
            raise FileNotFoundError(f'找不到原聲提示音檔：{prompt_audio}')
        # Fail before loading the large model for pointers/corrupt audio files.
        sf.info(prompt_audio)
        prompt_kwargs = {'prompt_text': ref['text'], 'prompt_wav_path': str(prompt_audio)}
        print(f'使用原聲提示：{profile_path}；逐字稿：{ref["text"]}', flush=True)

    print(f"[1/4] 載入 tokenizer：{model_dir}", flush=True)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json")
    )

    print(f"[2/4] 載入模型（裝置：{device}）...", flush=True)
    model = BlueMagpieModel.from_local(
        str(model_dir), tokenizer=tokenizer, training=False, device=device
    )

    speaker_centroid = None
    if voice_path:
        if not voice_path.is_file():
            raise FileNotFoundError(f"找不到聲線檔：{voice_path}")
        speaker_centroid = torch.load(
            voice_path, map_location="cpu", weights_only=True
        )
        print(f"[3/4] 使用聲線：{voice_path.name}", flush=True)
    else:
        print("[3/4] 使用模型預設聲線", flush=True)

    torch.manual_seed(args.seed)
    print(f"[4/4] 產生語音：{text}", flush=True)
    chunks = split_text(text)
    waves = []
    with torch.inference_mode():
        for index, chunk in enumerate(chunks):
            print(f"段落 {index + 1}/{len(chunks)}：{chunk}", flush=True)
            audio = model.generate(
                target_text=chunk,
                speaker_centroid=speaker_centroid,
                cfg_value=args.cfg,
                inference_timesteps=args.steps,
                **prompt_kwargs,
            )
            wave = audio.squeeze().detach().float().cpu().numpy()
            if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
                raise RuntimeError("模型回傳無效波形。")
            if index:
                waves.append(np.zeros(int(model.sample_rate * .25), dtype=np.float32))
            waves.append(wave)
    waveform = np.concatenate(waves)
    if waveform.ndim != 1 or waveform.size == 0:
        raise RuntimeError(f"模型回傳了無效波形，shape={waveform.shape}")
    if not np.isfinite(waveform).all():
        raise RuntimeError("模型回傳的波形包含 NaN 或 Infinity。")

    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, waveform, model.sample_rate, subtype="PCM_16")
    duration = waveform.size / model.sample_rate
    print(
        f"完成：{output}\n"
        f"取樣率：{model.sample_rate} Hz；長度：{duration:.2f} 秒；"
        f"樣本數：{waveform.size}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        raise SystemExit(1)
