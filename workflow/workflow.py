"""台灣藍雀的使用入口。menu 開啟中文選單，fit 建立聲線，speak 讀稿，run 一次完成兩步。"""

import argparse
import logging
import math
import sys
from pathlib import Path

from app.runtime import (
    ASSETS, BASE_ID, PROFILES, RUNS, WORKFLOW_DIR, ffmpeg_path, progress, require_assets, safe_name, synthesis_device,
)


def bounded_int(low, high):
    def parse(value):
        message = f"請輸入 {low} 到 {high} 之間的整數。"
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(message) from None
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(message)
        return number
    return parse


def timestamp(value):
    try:
        parts = value.split(":")
        if len(parts) not in (1, 2, 3):
            raise ValueError
        seconds = 0.
        for index, part in enumerate(parts):
            number = float(part) if index == len(parts) - 1 else int(part)
            if not math.isfinite(number) or number < 0 or (index and number >= 60):
                raise ValueError
            seconds = seconds * 60 + number
        return seconds
    except ValueError:
        raise argparse.ArgumentTypeError("請輸入秒數，或 HH:MM:SS 格式。") from None


def input_options(parser):
    parser.add_argument("--video", type=Path, required=True, help="本機影片或音檔")
    parser.add_argument("--audio-track", type=bounded_int(1, 64), default=1, help="音軌編號，第一條為 1")
    parser.add_argument("--speaker-at", type=timestamp, help="多位講者時，目標講者單獨說話的時間點")


def output_options(parser):
    parser.add_argument("--name", help="輸出資料夾名稱，省略時自動命名")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")


def manuscript_options(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--script", type=Path, help="UTF-8 講稿檔案，可使用 TXT 或 Markdown")
    source.add_argument("--text", help="直接帶入講稿文字")


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("menu", help="開啟中文操作選單")
    commands.add_parser("doctor", help="檢查本機模型、工具與 CUDA")
    fit = commands.add_parser("fit", help="從影片音軌建立新的單一講者聲線")
    speak = commands.add_parser("speak", help="用已建立的聲線朗讀講稿")
    run = commands.add_parser("run", help="一次建立聲線並朗讀講稿")
    for child in (fit, speak, run):
        child.add_argument("--profile", required=True, help="聲線的資料夾名稱")
        child.add_argument("--threads", type=bounded_int(1, 32), default=8)
    for child in (fit, run):
        input_options(child)
    for child in (speak, run):
        output_options(child)
    for child in (speak, run):
        manuscript_options(child)
    return parser.parse_args(argv)


def reserve_run(name):
    from datetime import datetime
    from tempfile import mkdtemp

    RUNS.mkdir(exist_ok=True)
    if name is None:
        return Path(mkdtemp(prefix=f"speech-{datetime.now():%Y%m%d-%H%M%S}-", dir=RUNS))
    folder = RUNS / safe_name(name)
    try:
        folder.mkdir()
    except FileExistsError:
        raise ValueError(f"已存在輸出資料夾 {folder}，請使用新名稱或省略 --name。") from None
    return folder


def doctor():
    import bluemagpie
    import torch
    from app.speech_selection import load_recognizer
    from app.contextual_prosody import parse_praat
    from app.manuscript import lexical_tokenizer, pronunciation_tools

    require_assets(fit=True)
    ffmpeg = ffmpeg_path()
    load_recognizer()
    parse_praat()
    pronunciation_tools()
    lexical_tokenizer().initialize()
    print(f"工作流 {WORKFLOW_DIR}\n底座 {BASE_ID} ({ASSETS / 'base'})\n實作 {bluemagpie.__file__}\nFFmpeg {ffmpeg}")
    print(f"合成裝置 {'CUDA' if torch.cuda.is_available() else 'CPU'}｜模型與朗讀工具可用。")


def read_manuscript(args):
    if args.script is None:
        text = args.text
    else:
        if not args.script.is_file():
            raise ValueError(f"找不到講稿檔案 {args.script}")
        try:
            text = args.script.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(f"請將講稿另存為 UTF-8 文字檔後再使用 {args.script}") from None
    if not text.strip():
        raise ValueError("講稿沒有可朗讀的文字。")
    return text


def execute(args):
    """選單和命令列共用這裡。先讀稿與確認輸入，再開始耗時的建聲或合成。"""
    if args.command == "doctor":
        doctor()
        return

    folder = PROFILES / safe_name(args.profile)
    if args.command in ("speak", "run"):
        text = read_manuscript(args)
        from app.manuscript import prepare_groups
        from app.narration import speak

        groups = prepare_groups(text)
        device = synthesis_device(args.device)

    from app.enrollment import fit_profile, load_profile

    if args.command in ("fit", "run"):
        profile = fit_profile(args.video, folder, args.audio_track - 1, args.speaker_at, args.threads)
        if args.command == "fit":
            return
    else:
        profile = load_profile(folder)

    require_assets()
    destination = reserve_run(args.name)
    try:
        speak(folder, profile, groups, destination, device, args.threads)
    finally:
        if not any(destination.iterdir()):
            destination.rmdir()


def main():
    argv = sys.argv[1:] or (["menu"] if sys.stdin.isatty() else ["--help"])
    args = arguments(argv)
    progress.setLevel(logging.INFO)
    progress.propagate = False
    progress.addHandler(logging.StreamHandler(sys.stdout))
    if args.command == "menu":
        from app.menu import show_menu

        show_menu(arguments, execute)
    else:
        execute(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(f"工作流未完成｜{error}", file=sys.stderr)
        sys.exit(1)
