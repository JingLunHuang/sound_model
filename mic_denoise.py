#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Microphone noise reduction GUI / CLI. Python 3.9+; FFmpeg/ffprobe required."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading


def find_tool(name):
    """Support executables beside this script, in ffmpeg/bin, or in PATH."""
    root = Path(__file__).resolve().parent
    exe = name + ('.exe' if os.name == 'nt' else '')
    for folder in (root, root / 'bin', root / 'ffmpeg' / 'bin'):
        if (folder / exe).is_file():
            return str(folder / exe)
    result = shutil.which(name)
    if not result:
        raise RuntimeError(f'找不到 {exe}，請安裝 FFmpeg 並加入 PATH，或放在程式旁邊。')
    return result


def popen_options():
    return {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}


def probe(path):
    cmd = [find_tool('ffprobe'), '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', **popen_options())
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or '無法讀取檔案')
    info = json.loads(result.stdout)
    audio = [s for s in info.get('streams', []) if s.get('codec_type') == 'audio']
    video = [s for s in info.get('streams', []) if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')]
    if not audio:
        raise RuntimeError('找不到音軌。')
    try:
        duration = float(info.get('format', {}).get('duration') or audio[0].get('duration') or 0)
    except (TypeError, ValueError):
        duration = 0
    return {'duration': duration, 'audio': audio[0], 'video': video[0] if video else None}


def audio_filter(strength=35, noise_floor=-50, highpass=70, track=True):
    """0-100 strength maps to 0-40 dB maximum spectral attenuation.
    At zero the spectral denoiser is bypassed; high-pass remains independent.
    """
    if not 0 <= strength <= 100 or not -80 <= noise_floor <= -20 or not 0 <= highpass <= 200:
        raise ValueError('強度 0～100、噪音底限 -80～-20 dB、低切 0～200 Hz。')
    filters = []
    if highpass:
        filters.append(f'highpass=f={int(highpass)}')
    if strength:
        filters.append(f'afftdn=nr={strength * 0.4:.2f}:nf={noise_floor:.1f}:tn={int(track)}:gs=5')
    return ','.join(filters)


AUDIO_FORMATS = {'.wav': ['-c:a', 'pcm_s16le'], '.m4a': ['-c:a', 'aac', '-b:a', '128k'],
                 '.mp3': ['-c:a', 'libmp3lame', '-b:a', '192k'], '.flac': ['-c:a', 'flac']}
VIDEO_FORMATS = {'.mp4', '.mkv', '.mov'}


def make_command(source, target, info, filters='', preview=None):
    target = Path(target)
    ext = target.suffix.lower()
    cmd = [find_tool('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-progress', 'pipe:1', '-nostats']
    if preview is not None:
        start, length = preview
        cmd += ['-ss', f'{start:.3f}']
    cmd += ['-i', str(source)]
    if preview is not None:
        cmd += ['-t', f'{length:.3f}']
    if ext in VIDEO_FORMATS:
        if not info['video']:
            raise ValueError('此來源沒有視訊軌，請輸出 WAV、M4A、MP3 或 FLAC。')
        cmd += ['-map', f"0:{info['video']['index']}", '-c:v', 'copy', '-map', f"0:{info['audio']['index']}", '-c:a', 'aac', '-b:a', '192k']
    elif ext in AUDIO_FORMATS:
        cmd += ['-map', f"0:{info['audio']['index']}", '-vn'] + AUDIO_FORMATS[ext]
    else:
        raise ValueError('不支援的輸出格式。請使用 WAV、M4A、MP3、FLAC、MP4、MOV 或 MKV。')
    if filters:
        cmd += ['-af', filters]
    return cmd + [str(target)]


def process(source, target, strength=35, noise_floor=-50, highpass=70, track=True,
            preview=None, original=False, progress=None, cancel=None, overwrite=False):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        raise ValueError('輸出檔不能與原始檔相同。')
    if target.exists() and not overwrite:
        raise FileExistsError(f'輸出檔已存在：{target}')
    info = probe(source)
    filters = '' if original else audio_filter(strength, noise_floor, highpass, track)
    if preview is not None:
        start, length = preview
        if start < 0 or length <= 0 or (info['duration'] and start >= info['duration']):
            raise ValueError('試聽時間超出錄音範圍。')
        total = min(length, info['duration'] - start) if info['duration'] else length
    else:
        total = info['duration']
    # Write to a temporary file on the same filesystem; never damage an existing file if processing fails.
    with tempfile.TemporaryDirectory(prefix='.denoise-', dir=target.parent) as temp:
        partial = Path(temp) / ('output' + target.suffix)
        cmd = make_command(source, partial, info, filters, preview)
        with tempfile.TemporaryFile(mode='w+b') as errors:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True, encoding='utf-8', errors='replace', **popen_options())
            # Poll for cancellation even when FFmpeg is not writing progress lines.
            done = threading.Event()
            def watcher():
                while not done.wait(0.15):
                    if cancel is not None and cancel.is_set():
                        try:
                            p.terminate()
                        except OSError:
                            pass
                        return
            threading.Thread(target=watcher, daemon=True).start()
            try:
                for line in p.stdout:
                    if progress and total and line.startswith('out_time_us='):
                        try:
                            progress(max(0, min(99, float(line.split('=', 1)[1]) / 1e6 / total * 100)))
                        except ValueError:
                            pass
                code = p.wait()
            finally:
                done.set()
                if p.poll() is None:
                    p.kill()
                    p.wait()
                p.stdout.close()
            if cancel is not None and cancel.is_set():
                raise InterruptedError('已取消。')
            if code:
                errors.seek(0)
                raise RuntimeError(errors.read().decode('utf-8', errors='replace').strip() or f'FFmpeg failed ({code})')
        if not overwrite and target.exists():
            raise FileExistsError(f'輸出檔已存在：{target}')
        os.replace(partial, target)
    if progress:
        progress(100)
    return target


def gui(parent=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    standalone = parent is None
    root = tk.Tk() if standalone else ttk.Frame(parent)
    if standalone:
        root.title('麥克風降噪工具 | Mic Denoise')
        root.geometry('760x650')
        root.minsize(640, 600)
    else:
        root.pack(fill='both', expand=True)
    style = ttk.Style(root)
    style.configure('Title.TLabel', font=('Segoe UI', 17, 'bold'))
    style.configure('Hint.TLabel', foreground='#666666')
    frame = ttk.Frame(root, padding=20)
    frame.pack(fill='both', expand=True)
    frame.columnconfigure(1, weight=1)
    source = tk.StringVar()
    strength = tk.IntVar(value=35)
    floor = tk.IntVar(value=-50)
    highpass = tk.IntVar(value=70)
    track = tk.BooleanVar(value=True)
    start = tk.StringVar(value='0')
    length = tk.StringVar(value='15')
    summary = tk.StringVar(value='請選擇錄音或影片')
    status = tk.StringVar(value='就緒')
    pct = tk.DoubleVar(value=0)
    events = queue.Queue()
    state = {'busy': False, 'cancel': None, 'player': None, 'info': None, 'closing': False}
    cache = tempfile.TemporaryDirectory(prefix='mic-denoise-preview-')
    buttons = []

    def stop_audio():
        if os.name == 'nt':
            import winsound
            winsound.PlaySound(None, 0)
        p = state.get('player')
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        state['player'] = None

    def select_file(path=None):
        if state['busy']:
            return
        path = path or filedialog.askopenfilename(filetypes=[('影音檔案', '*.mp4 *.m4a *.wav *.mp3 *.aac *.flac *.ogg *.opus *.mkv *.mov *.webm *.avi'), ('所有檔案', '*.*')])
        if not path:
            return
        try:
            info = probe(path)
        except Exception as exc:
            messagebox.showerror('無法開啟', str(exc))
            return
        stop_audio()
        source.set(path)
        state['info'] = info
        duration = info['duration']
        kind = '包含視訊' if info['video'] else '純音訊'
        summary.set(f"{kind}　|　{duration / 60:.2f} 分鐘　|　{info['audio'].get('sample_rate', '?')} Hz　|　{info['audio'].get('channels', '?')} 聲道")
        start.set('0')
        status.set('已載入，可調整參數或試聽。')
        pct.set(0)

    def preset(s, f, h):
        strength.set(s); floor.set(f); highpass.set(h); track.set(True)

    def scale(row, name, var, minimum, maximum, unit, hint):
        ttk.Label(frame, text=name).grid(row=row, column=0, sticky='w', pady=(8, 0))
        # tk.Scale uses integral increments and exposes the exact chosen value.
        slider = tk.Scale(frame, variable=var, from_=minimum, to=maximum, orient='horizontal', resolution=1, showvalue=False, highlightthickness=0, bd=0)
        slider.grid(row=row, column=1, sticky='ew', padx=10, pady=(8, 0))
        value = tk.StringVar()
        def update(*_):
            value.set(f'{var.get()} {unit}')
        var.trace_add('write', update)
        update()
        ttk.Label(frame, textvariable=value, width=11, anchor='e').grid(row=row, column=2, sticky='e', pady=(8, 0))
        ttk.Label(frame, text=hint, style='Hint.TLabel', wraplength=570).grid(row=row+1, column=1, columnspan=2, sticky='w', padx=10)

    def launch(target, preview=None, original=False, overwrite=False):
        if state['busy'] or not source.get():
            return
        stop_audio()
        state['busy'] = True
        token = threading.Event()
        state['cancel'] = token
        for b in buttons:
            b.configure(state='disabled')
        cancel_btn.configure(state='normal')
        pct.set(0)
        status.set('正在產生試聽片段…' if preview else '正在處理完整檔案…')
        args = (source.get(), target, strength.get(), floor.get(), highpass.get(), track.get())
        def worker():
            try:
                out = process(*args, preview=preview, original=original, progress=lambda x: events.put(('progress', x)), cancel=token, overwrite=overwrite)
                events.put(('done', (out, preview is not None)))
            except InterruptedError:
                events.put(('cancelled', None))
            except Exception as exc:
                events.put(('error', str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def preview_audio(original):
        if not source.get():
            messagebox.showinfo('提示', '請先選擇影音檔。')
            return
        try:
            start_s, length_s = float(start.get()), float(length.get())
            if start_s < 0 or not 1 <= length_s <= 60:
                raise ValueError('起始時間需大於等於 0；試聽長度為 1～60 秒。')
            if os.name != 'nt':
                find_tool('ffplay')
        except Exception as exc:
            messagebox.showerror('試聽設定', str(exc))
            return
        target = Path(cache.name) / ('original.wav' if original else 'filtered.wav')
        launch(target, (start_s, length_s), original, True)

    def play(path):
        if os.name == 'nt':
            import winsound
            # winsound plays asynchronously; no ffplay installation needed on Windows.
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        else:
            state['player'] = subprocess.Popen([find_tool('ffplay'), '-nodisp', '-autoexit', '-loglevel', 'error', str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **popen_options())

    def export():
        if not source.get():
            messagebox.showinfo('提示', '請先選擇影音檔。')
            return
        src = Path(source.get())
        has_video = bool(state['info']['video'])
        formats = [('WAV 無損音訊', '*.wav'), ('M4A 音訊', '*.m4a'), ('MP3 音訊', '*.mp3'), ('FLAC 無損音訊', '*.flac')]
        if has_video:
            formats = [('MP4 影片', '*.mp4'), ('MKV 影片', '*.mkv'), ('MOV 影片', '*.mov')] + formats
        ext = '.mp4' if has_video else '.wav'
        target = filedialog.asksaveasfilename(initialdir=str(src.parent), initialfile=src.stem + '_denoised' + ext, defaultextension=ext, filetypes=formats, confirmoverwrite=True)
        if target:
            launch(target, overwrite=True)

    def set_idle():
        state['busy'] = False
        for b in buttons:
            b.configure(state='normal')
        cancel_btn.configure(state='disabled')

    def poll():
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == 'progress':
                    pct.set(value)
                    continue
                set_idle()
                if kind == 'done':
                    path, is_preview = value
                    if is_preview and not state['closing']:
                        try:
                            play(path)
                            status.set('正在試聽；可切換原音／降噪版本。')
                        except Exception as exc:
                            status.set('無法播放試聽。')
                            messagebox.showerror('播放失敗', str(exc))
                    else:
                        status.set(f'已輸出：{path.name}')
                        if not state['closing']:
                            messagebox.showinfo('完成', f'已儲存：\n{path}')
                elif kind == 'cancelled':
                    pct.set(0); status.set('已取消。')
                else:
                    status.set('處理失敗。')
                    if not state['closing']:
                        messagebox.showerror('處理失敗', value)
        except queue.Empty:
            pass
        if state['closing'] and not state['busy']:
            stop_audio()
            cache.cleanup()
            root.destroy()
        else:
            root.after(100, poll)

    def close():
        state['closing'] = True
        if state['busy']:
            state['cancel'].set()
            status.set('正在取消處理…')
        else:
            stop_audio(); cache.cleanup(); root.destroy()

    ttk.Label(frame, text='麥克風降噪工具', style='Title.TLabel').grid(row=0, column=0, columnspan=3, sticky='w')
    ttk.Label(frame, text='本機 FFT 頻譜降噪，不需 API，不上傳音訊。', style='Hint.TLabel').grid(row=1, column=0, columnspan=3, sticky='w', pady=(4, 16))
    ttk.Label(frame, text='來源檔案').grid(row=2, column=0, sticky='w')
    ttk.Entry(frame, textvariable=source, state='readonly').grid(row=2, column=1, sticky='ew', padx=10)
    b = ttk.Button(frame, text='選擇檔案', command=select_file); b.grid(row=2, column=2, sticky='ew'); buttons.append(b)
    ttk.Label(frame, textvariable=summary, style='Hint.TLabel').grid(row=3, column=0, columnspan=3, sticky='w', pady=(6, 14))
    presets = ttk.Frame(frame); presets.grid(row=4, column=0, columnspan=3, sticky='w')
    ttk.Label(presets, text='快速設定：').pack(side='left')
    for text, s, f, h in [('輕度', 20, -55, 50), ('自然', 35, -50, 70), ('強效', 70, -42, 90)]:
        ttk.Button(presets, text=text, command=lambda s=s, f=f, h=h: preset(s, f, h)).pack(side='left', padx=4)
    scale(5, '降噪強度', strength, 0, 100, '%', '越高抑制越強；過高可能損失人聲細節。')
    scale(7, '噪音底限', floor, -80, -20, 'dB', '越接近 0，越容易把較大的聲音視為噪音。')
    scale(9, '低頻濾除', highpass, 0, 200, 'Hz', '減少風聲、低頻震動與電源嗡聲；0 為停用。')
    ttk.Checkbutton(frame, text='自動追蹤背景噪音', variable=track).grid(row=11, column=1, sticky='w', padx=10, pady=(8, 10))
    ttk.Separator(frame).grid(row=12, column=0, columnspan=3, sticky='ew', pady=(6, 12))
    timing = ttk.Frame(frame); timing.grid(row=13, column=0, columnspan=3, sticky='w')
    ttk.Label(timing, text='試聽起始（秒）').pack(side='left')
    ttk.Entry(timing, textvariable=start, width=8).pack(side='left', padx=(6, 18))
    ttk.Label(timing, text='長度（秒）').pack(side='left')
    ttk.Entry(timing, textvariable=length, width=6).pack(side='left', padx=6)
    preview_row = ttk.Frame(frame); preview_row.grid(row=14, column=0, columnspan=3, sticky='ew', pady=(12, 12))
    for label, callback in [('▶ 原音試聽', lambda: preview_audio(True)), ('▶ 降噪後試聽', lambda: preview_audio(False))]:
        b = ttk.Button(preview_row, text=label, command=callback); b.pack(side='left', padx=(0, 8)); buttons.append(b)
    ttk.Button(preview_row, text='停止播放', command=stop_audio).pack(side='left')
    ttk.Progressbar(frame, variable=pct, maximum=100).grid(row=15, column=0, columnspan=3, sticky='ew', pady=(8, 6))
    ttk.Label(frame, textvariable=status, wraplength=680).grid(row=16, column=0, columnspan=3, sticky='w')
    b = ttk.Button(frame, text='輸出完整檔案', command=export); b.grid(row=17, column=1, sticky='ew', padx=10, pady=(12, 0)); buttons.append(b)
    cancel_btn = ttk.Button(frame, text='取消處理', command=lambda: state['cancel'].set() if state['cancel'] else None, state='disabled')
    cancel_btn.grid(row=17, column=2, sticky='ew', pady=(12, 0))
    if standalone:
        root.protocol('WM_DELETE_WINDOW', close)
    root.after(100, poll)
    if standalone:
        root.mainloop()
    return {'frame': root, 'load': select_file, 'close': close, 'state': state}


def main():
    parser = argparse.ArgumentParser(description='Mic Denoise | 本機麥克風降噪')
    parser.add_argument('input', nargs='?', help='原始音訊或影片')
    parser.add_argument('output', nargs='?', help='輸出檔案；省略兩個檔名則開啟 GUI')
    parser.add_argument('--strength', type=int, default=35, help='降噪強度 0～100 (default: 35)')
    parser.add_argument('--noise-floor', type=int, default=-50, help='噪音底限 -80～-20 dB (default: -50)')
    parser.add_argument('--highpass', type=int, default=70, help='低切 0～200 Hz (default: 70)')
    parser.add_argument('--no-track', action='store_true', help='停用自動追蹤噪音')
    parser.add_argument('--overwrite', action='store_true', help='允許覆寫既有輸出檔')
    args = parser.parse_args()
    if not args.input and not args.output:
        gui(); return
    if not args.input or not args.output:
        parser.error('請同時指定輸入與輸出檔名，或不帶參數開啟 GUI。')
    try:
        out = process(args.input, args.output, args.strength, args.noise_floor, args.highpass, not args.no_track,
                      progress=lambda p: print(f'\rProcessing: {p:5.1f}%', end='', flush=True), overwrite=args.overwrite)
        print(f'\nSaved: {out}')
    except Exception as exc:
        print(f'\nError: {exc}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
