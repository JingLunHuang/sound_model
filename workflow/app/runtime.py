"""解析工作流、模型和成品的位置，並用 FFmpeg 取出指定音軌。"""

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


WORKFLOW_DIR = Path(__file__).resolve().parents[1]
ASSETS = WORKFLOW_DIR.parent / "voice_model"
PROFILES = WORKFLOW_DIR / "profiles"
RUNS = WORKFLOW_DIR / "runs"
BASE_ID = "OpenFormosa/BlueMagpie-TTS"
VAD = ASSETS / "vad" / "silero_vad.onnx"
TEXT_TOOLS = WORKFLOW_DIR / "tools"
RATE = 48_000
SOURCE_RATE = 16_000
SCHEMA = 1

# 以工作流位置尋找隨附的底座程式與套件，解壓到其他磁碟也能使用。
progress = logging.getLogger("voice_workflow.progress")
sys.path.insert(0, str(WORKFLOW_DIR.parent / "BlueMagpie-TTS" / "src"))
sys.path.insert(0, str(TEXT_TOOLS))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def safe_name(value):
    value = value.strip()
    if (not value or len(value) > 70 or value.endswith(".") or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
            or value in (".", "..")
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]", value.split(".")[0], re.I)):
        raise ValueError("請使用有效的資料夾名稱，且勿包含路徑符號。")
    return value


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    staged = path.with_suffix(".partial.json")
    staged.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def ffmpeg_path():
    bundled = WORKFLOW_DIR.parent / "runtime" / "ffmpeg" / "ffmpeg.exe"
    if bundled.is_file():
        return str(bundled)
    command = shutil.which("ffmpeg")
    if command is None:
        raise ValueError("找不到 FFmpeg。請在同一個 PowerShell 執行 ffmpeg -version 確認 PATH。")
    return command


def require_assets(*, fit=False):
    files = [ASSETS / relative for relative in (
        "base/config.json", "base/pytorch_model.bin", "base/audiovae.pth", "base/tokenizer.json",
        "sensevoice/model.int8.onnx", "sensevoice/tokens.txt", "asr/model.safetensors", "wavlm/pytorch_model.bin",
    )]
    if fit:
        files += [VAD, *(ASSETS / "ecapa" / name for name in
                         ("hyperparams.yaml", "embedding_model.ckpt", "classifier.ckpt",
                          "mean_var_norm_emb.ckpt", "label_encoder.txt"))]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise ValueError("缺少本機執行檔案\n" + "\n".join(missing))
    if not (TEXT_TOOLS / "jieba" / "dict.txt").is_file():
        raise ValueError(f"找不到中文分詞工具 {TEXT_TOOLS / 'jieba'}")


def extract_audio(video, track, path):
    result = subprocess.run([ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                             "-i", str(video), "-map", f"0:a:{track}", "-vn", "-ac", "1", "-ar", str(SOURCE_RATE),
                             "-c:a", "pcm_s16le", str(path)], capture_output=True, check=False)
    if result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"擷取第 {track + 1} 條音軌失敗。\n{message}")


def synthesis_device(request):
    import torch

    if request == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("這個 Python 環境無法使用 CUDA，請改用 --device cpu 或 auto。")
    return request
