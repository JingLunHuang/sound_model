"""Local desktop UI for BlueMagpie TTS and mic_denoise."""
from pathlib import Path
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
import uuid
import winsound

import mic_denoise
from prompt_editor import PromptEditor

ROOT = Path(__file__).resolve().parent


class VoiceStudio:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.process = None
        self.busy = False
        self.cancelled = threading.Event()
        self.output = None
        self.started = 0
        self.closing = False
        root.title('Voice Studio｜文字轉語音・音訊降噪')
        root.geometry('1000x820')
        root.minsize(880, 760)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font=('Microsoft JhengHei UI', 10))
        style.configure('Title.TLabel', font=('Microsoft JhengHei UI', 19, 'bold'))
        style.configure('Accent.TButton', padding=(18, 9))
        head = ttk.Frame(root, padding=(22, 16))
        head.pack(fill='x')
        ttk.Label(head, text='Voice Studio', style='Title.TLabel').pack(anchor='w')
        ttk.Label(head, text='本機語音工作室  /  文字、聲音與降噪').pack(anchor='w', pady=(4, 0))
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill='both', expand=True, padx=18, pady=(0, 18))
        tts = ttk.Frame(self.tabs, padding=18)
        denoise = ttk.Frame(self.tabs)
        self.tabs.add(tts, text='  文字轉語音  ')
        self.tabs.add(denoise, text='  音訊降噪  ')
        self.denoiser = mic_denoise.gui(denoise)
        self.denoise_tab = denoise
        self.tts_tab = tts
        tts.columnconfigure(0, weight=1)
        tts.rowconfigure(2, weight=2)
        tts.rowconfigure(7, weight=1)
        bar = ttk.Frame(tts)
        bar.grid(row=0, column=0, sticky='ew')
        ttk.Label(bar, text='輸入要朗讀的文字').pack(side='left')
        ttk.Button(bar, text='匯入 TXT / Markdown', command=self.import_text).pack(side='right')
        ttk.Button(bar, text='填入測試文字', command=self.example).pack(side='right', padx=8)
        ttk.Label(tts, text='可直接貼上或編輯；匯入後會以文字框內容生成。單次上限 500 字，會自動分段。').grid(row=1, column=0, sticky='w', pady=6)
        self.text = ScrolledText(tts, height=6, wrap='word', font=('Microsoft JhengHei UI', 12), undo=True)
        self.text.grid(row=2, column=0, sticky='nsew')
        self.example()
        settings = ttk.LabelFrame(tts, text='生成參數', padding=12)
        settings.grid(row=3, column=0, sticky='ew', pady=12)
        self.cfg = tk.StringVar(value='2.0')
        self.steps = tk.StringVar(value='10')
        self.seed = tk.StringVar(value='42')
        self.device = tk.StringVar(value='cpu')
        self.voice = tk.BooleanVar(value=True)
        profiles = sorted(p.parent.name for p in (ROOT / 'workflow/profiles').glob('*/profile.json'))
        self.profile = tk.StringVar(value='Agent主講者' if 'Agent主講者' in profiles else (profiles[0] if profiles else ''))
        self.use_prompt = tk.BooleanVar(value=False)
        self.autoplay = tk.BooleanVar(value=True)
        for col, (label, var, lo, hi, inc) in enumerate([
            ('引導強度 CFG', self.cfg, 1, 5, .1), ('取樣步數', self.steps, 1, 50, 1), ('隨機種子', self.seed, 0, 2147483647, 1)]):
            ttk.Label(settings, text=label).grid(row=0, column=col, sticky='w', padx=8)
            ttk.Spinbox(settings, textvariable=var, from_=lo, to=hi, increment=inc, width=15).grid(row=1, column=col, padx=8, pady=6)
        ttk.Label(settings, text='推論裝置').grid(row=0, column=3, sticky='w', padx=8)
        ttk.Combobox(settings, textvariable=self.device, values=['cpu', 'cuda', 'auto'], state='readonly', width=12).grid(row=1, column=3, padx=8)
        ttk.Checkbutton(settings, text='使用所選講者聲線', variable=self.voice).grid(row=2, column=0, columnspan=2, sticky='w', padx=8)
        ttk.Checkbutton(settings, text='完成後自動播放', variable=self.autoplay).grid(row=2, column=2, columnspan=2, sticky='w')
        ttk.Label(settings, text='預設使用 CPU；CUDA 需要相容的 PyTorch 與足夠顯存。載入與生成可能需要數分鐘。').grid(row=3, column=0, columnspan=4, sticky='w', padx=8, pady=(8, 0))
        ttk.Label(settings, text='講者設定').grid(row=4, column=0, sticky='w', padx=8, pady=6)
        ttk.Combobox(settings, textvariable=self.profile, values=profiles, state='readonly', width=16).grid(row=4, column=1)
        ttk.Checkbutton(settings, text='使用原聲提示（逐字稿＋音檔）', variable=self.use_prompt).grid(row=4, column=2, columnspan=2, sticky='w')
        actions = ttk.Frame(tts)
        actions.grid(row=4, column=0, sticky='ew')
        self.generate_button = ttk.Button(actions, text='產生語音', style='Accent.TButton', command=self.generate)
        self.generate_button.pack(side='left')
        self.cancel_button = ttk.Button(actions, text='取消生成', state='disabled', command=self.cancel)
        self.cancel_button.pack(side='left', padx=8)
        self.result_buttons = []
        for label, callback in [('播放', self.play), ('另存音檔', self.save), ('送到降噪', self.send_denoise)]:
            b = ttk.Button(actions, text=label, state='disabled', command=callback)
            b.pack(side='left', padx=4)
            self.result_buttons.append(b)
        ttk.Button(actions, text='停止播放', command=lambda: winsound.PlaySound(None, 0)).pack(side='left', padx=4)
        self.status = tk.StringVar(value='就緒。請輸入文字後按「產生語音」。')
        ttk.Label(tts, textvariable=self.status, wraplength=880).grid(row=5, column=0, sticky='w', pady=8)
        self.progress = ttk.Progressbar(tts, mode='indeterminate')
        self.progress.grid(row=6, column=0, sticky='ew', pady=(0, 8))
        self.log = ScrolledText(tts, height=8, wrap='word', state='disabled', font=('Consolas', 10))
        self.log.grid(row=7, column=0, sticky='nsew')
        ttk.Label(tts, text='輸出保存在專案 outputs 資料夾；每次生成使用獨立檔名。').grid(row=8, column=0, sticky='w', pady=(8, 0))
        prompts = ttk.Frame(self.tabs)
        self.tabs.add(prompts, text='  提示詞／講稿  ')
        self.prompt_editor = PromptEditor(prompts, ROOT, self.use_text)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(150, self.poll)

    def example(self):
        try:
            value = (ROOT / 'prompts/test_text.txt').read_text(encoding='utf-8-sig')
            self.text.delete('1.0', 'end')
            self.text.insert('1.0', value.strip())
        except Exception as exc:
            messagebox.showerror('讀取測試文字失敗', str(exc))

    def use_text(self, value):
        self.text.delete('1.0', 'end')
        self.text.insert('1.0', value)
        self.tabs.select(self.tts_tab)

    def import_text(self):
        path = filedialog.askopenfilename(filetypes=[('文字檔', '*.txt *.md'), ('所有檔案', '*.*')])
        if not path:
            return
        try:
            if Path(path).stat().st_size > 1024 * 1024:
                raise ValueError('文字檔請小於 1 MB。')
            value = Path(path).read_text(encoding='utf-8-sig')
            self.text.delete('1.0', 'end')
            self.text.insert('1.0', value)
        except Exception as exc:
            messagebox.showerror('匯入失敗（請使用 UTF-8）', str(exc))

    def generate(self):
        if self.busy:
            return
        if self.prompt_editor.dirty():
            messagebox.showinfo('提示詞尚未儲存', '請先儲存或重新載入提示詞頁的修改，再生成語音。')
            return
        try:
            value = self.text.get('1.0', 'end').strip()
            if not 1 <= len(value) <= 500:
                raise ValueError('請輸入 1～500 字。')
            cfg, steps, seed = float(self.cfg.get()), int(self.steps.get()), int(self.seed.get())
            if not (1 <= cfg <= 5 and 1 <= steps <= 50 and 0 <= seed <= 2147483647):
                raise ValueError('CFG：1～5；步數：1～50；種子：0～2147483647。')
            run = ROOT / 'outputs' / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
            run.mkdir(parents=True)
            script = run / 'input.txt'
            script.write_text(value, encoding='utf-8')
            target = run / 'speech.wav'
            cmd = [sys.executable, '-u', str(ROOT / 'text_to_speech.py'), '--text-file', str(script), '--output', str(target), '--device', self.device.get(), '--cfg', str(cfg), '--steps', str(steps), '--seed', str(seed)]
            if not self.voice.get():
                cmd.append('--no-voice')
            if self.voice.get() or self.use_prompt.get():
                profile_dir = ROOT / 'workflow/profiles' / self.profile.get()
                if not self.profile.get() or not (profile_dir / 'profile.json').is_file():
                    raise ValueError('請選擇有效講者設定。')
                cmd += ['--voice', str(profile_dir / 'speaker_centroid.pt')]
                if self.use_prompt.get():
                    cmd += ['--prompt-profile', str(profile_dir / 'profile.json')]
        except Exception as exc:
            messagebox.showerror('參數錯誤', str(exc))
            return
        self.busy = True
        self.cancelled.clear()
        self.started = time.monotonic()
        self.generate_button.configure(state='disabled')
        self.cancel_button.configure(state='normal')
        self.progress.start()
        self.status.set('正在載入模型…')
        threading.Thread(target=self.worker, args=(cmd, target), daemon=True).start()

    def worker(self, cmd, target):
        try:
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
            with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', **mic_denoise.popen_options()) as p:
                self.process = p
                if self.cancelled.is_set():
                    self.kill_process()
                with (target.parent / 'generation.log').open('w', encoding='utf-8') as log:
                    for line in p.stdout:
                        log.write(line)
                        log.flush()
                        self.events.put(('log', line))
                code = p.wait()
            if self.cancelled.is_set():
                self.events.put(('cancelled', None))
            elif code or not target.is_file():
                self.events.put(('error', f'生成失敗（exit {code}）。請查看下方記錄及 outputs 內的 generation.log。'))
            else:
                self.events.put(('done', target))
        except Exception as exc:
            self.events.put(('error', str(exc)))
        finally:
            self.process = None

    def kill_process(self):
        p = self.process
        if p is not None and p.poll() is None:
            subprocess.run(['taskkill', '/PID', str(p.pid), '/T', '/F'], capture_output=True, **mic_denoise.popen_options())

    def cancel(self):
        self.cancelled.set()
        self.cancel_button.configure(state='disabled')
        self.status.set('正在取消生成…')
        threading.Thread(target=self.kill_process, daemon=True).start()

    def play(self):
        if self.output:
            try:
                winsound.PlaySound(str(self.output), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            except Exception as exc:
                messagebox.showerror('播放失敗', str(exc))

    def save(self):
        if not self.output:
            return
        path = filedialog.asksaveasfilename(defaultextension='.wav', initialfile='speech.wav', filetypes=[('WAV 音檔', '*.wav')])
        if path:
            try:
                if Path(path).resolve() != self.output.resolve():
                    shutil.copy2(self.output, path)
            except Exception as exc:
                messagebox.showerror('儲存失敗', str(exc))

    def send_denoise(self):
        if self.denoiser['state']['busy']:
            messagebox.showinfo('降噪處理中', '請等目前降噪處理完成。')
        elif self.output:
            self.denoiser['load'](str(self.output))
            self.tabs.select(self.denoise_tab)

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'log':
                    self.log.configure(state='normal')
                    self.log.insert('end', value)
                    self.log.see('end')
                    self.log.configure(state='disabled')
                    continue
                self.busy = False
                self.progress.stop()
                self.generate_button.configure(state='normal')
                self.cancel_button.configure(state='disabled')
                if kind == 'done':
                    self.output = value
                    self.status.set(f'完成：{value}')
                    for button in self.result_buttons:
                        button.configure(state='normal')
                    if self.autoplay.get() and not self.closing:
                        self.play()
                else:
                    self.status.set('已取消生成。' if kind == 'cancelled' else value)
        except queue.Empty:
            pass
        if self.busy and not self.cancelled.is_set():
            self.status.set(f'正在載入模型／生成語音，已經過 {int(time.monotonic() - self.started)} 秒；詳細進度見下方記錄。')
        if self.closing and not self.busy and not self.denoiser['state']['busy']:
            self.root.destroy()
            return
        self.root.after(150, self.poll)

    def close(self):
        if not self.closing and not self.prompt_editor.allow_discard():
            return
        self.closing = True
        if self.busy:
            self.cancel()
        winsound.PlaySound(None, 0)
        self.denoiser['close']()


if __name__ == '__main__':
    root = tk.Tk()
    app = VoiceStudio(root)
    root.mainloop()
