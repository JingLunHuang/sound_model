"""把初次使用者填入的影片、聲線與講稿交給命令列共用的工作流。"""

import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from .runtime import PROFILES, WORKFLOW_DIR, safe_name


def ask_file(label):
    while True:
        value = input(f"{label}路徑（可將檔案拖入視窗）　").strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = WORKFLOW_DIR / path
        if value and path.is_file():
            return str(path.resolve())
        print(f"找不到{label}檔案，請重新輸入。")


def choose_profile():
    names = sorted(path.parent.name for path in PROFILES.glob("*/profile.json") if path.is_file())
    if not names:
        raise ValueError("還沒有聲線，請先選 2，從影片建立聲線。")
    for index, name in enumerate(names, 1):
        print(f"  {index}. {name}")
    while True:
        answer = input("聲線編號（按 Enter 使用第 1 個）　").strip() or "1"
        if answer.isdecimal() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        print("請選擇清單中的編號。")


def collect_arguments(command):
    if command == "speak":
        name = choose_profile()
        options = [command, f"--profile={name}"]
    else:
        video = ask_file("影片或音檔")
        name = safe_name(input("新聲線名稱　"))
        options = [command, f"--video={video}", f"--profile={name}"]
        track = input("音軌編號（按 Enter 使用第 1 條）　").strip()
        anchor = input("目標講者獨自說話的時間（例如 00:02:34，按 Enter 自動選主講者）　").strip()
        if track:
            options.append(f"--audio-track={track}")
        if anchor:
            options.append(f"--speaker-at={anchor}")
    if command in ("speak", "run"):
        options.append(f"--script={ask_file('講稿')}")
    return options


def show_menu(parse_arguments, execute):
    actions = {"1": "speak", "2": "fit", "3": "run"}
    # 第三方套件會列出每批辨識及載入細節。選單顯示工作流的進度、成品位置和錯誤。
    with open(os.devnull, "w", encoding="utf-8") as library_output:
        while True:
            try:
                print("\n台灣藍雀語音工作流\n  1. 用現有聲線讀講稿\n  2. 從新影片建立聲線"
                      "\n  3. 從新影片建立聲線並讀稿\n  0. 離開")
                choice = input("請選擇　").strip()
                if choice == "0":
                    return
                if choice not in actions:
                    print("請輸入 0 到 3。")
                    continue
                options = collect_arguments(actions[choice])
                try:
                    args = parse_arguments(options)
                except SystemExit:
                    # argparse 已顯示數值或時間格式錯誤，回主選單即可重試。
                    continue
                print("處理中，模型首次載入可能需要一點時間。", flush=True)
                with redirect_stdout(library_output), redirect_stderr(library_output):
                    execute(args)
            except (EOFError, KeyboardInterrupt):
                print("\n已離開工作流。")
                return
            except (ValueError, OSError, RuntimeError, ImportError) as error:
                print(f"無法完成。{error}")
