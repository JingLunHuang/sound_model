"""Edit real project text sources with conflict detection and recoverable saves."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText


def discover(root):
    root = Path(root)
    items = [(root / 'prompts/test_text.txt', 'text')]
    items += [(p, 'profile') for p in sorted((root / 'workflow/profiles').glob('*/profile.json'))]
    items += [(p, 'text') for p in sorted((root / 'workflow/講稿').rglob('*'))
              if p.is_file() and p.suffix.lower() in ('.txt', '.md')]
    return items


class TextSource:
    def __init__(self, root, path, kind):
        self.root, self.path, self.kind = Path(root), Path(path), kind
        self.path.resolve().relative_to(self.root.resolve())
        key = hashlib.sha256(str(self.path.relative_to(self.root)).encode()).hexdigest()
        self.backup = self.root / '.prompt-backups' / (key + '.bak')
        self.original = None

    def load(self):
        self.original = self.path.read_bytes()
        text = self.original.decode('utf-8-sig')
        if self.kind == 'profile':
            prompt = json.loads(text).get('prompt')
            if not isinstance(prompt, dict) or not prompt.get('file'):
                raise ValueError('此聲線沒有原聲提示音檔，請先使用工作流建立提示。')
            text = prompt.get('text', '')
        return text.replace('\r\n', '\n').replace('\r', '\n')

    @staticmethod
    def atomic_write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix='.prompt-')
        try:
            with os.fdopen(fd, 'wb') as file:
                file.write(data)
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def check_conflict(self):
        if self.original is None or self.path.read_bytes() != self.original:
            raise ValueError('檔案已被其他程式修改，請先重新載入再編輯。')

    def save(self, text):
        if not text.strip():
            raise ValueError('內容不能空白。')
        if len(text) > 100000:
            raise ValueError('內容不能超過 100,000 字。')
        self.check_conflict()
        if self.kind == 'profile':
            obj = json.loads(self.original.decode('utf-8-sig'))
            obj['prompt']['text'] = text.strip()
            payload = (json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
        else:
            payload = text.encode('utf-8')
        self.atomic_write(self.backup, self.original)
        self.atomic_write(self.path, payload)
        self.original = payload

    def restore(self):
        self.check_conflict()
        data = self.backup.read_bytes()
        self.atomic_write(self.path, data)
        return self.load()


class PromptEditor(ttk.Frame):
    def __init__(self, parent, root, use_text):
        super().__init__(parent, padding=18)
        self.pack(fill='both', expand=True)
        self.root_dir = Path(root)
        self.use_text = use_text
        self.source = None
        self.saved_text = ''
        self.items = discover(root)
        self.selected = tk.StringVar()
        self.labels = [f'{"原聲提示逐字稿" if k == "profile" else "文字／講稿"}｜{p.relative_to(root)}'
                       for p, k in self.items]
        ttk.Label(self, text='專案提示詞／講稿', style='Title.TLabel').pack(anchor='w')
        ttk.Label(self, text='原聲提示是參考音檔的逐字稿，需與錄音一致。專案沒有通用 system prompt。').pack(anchor='w', pady=8)
        self.selector = ttk.Combobox(self, values=self.labels, textvariable=self.selected, state='readonly')
        self.selector.pack(fill='x', pady=8)
        self.selector.bind('<<ComboboxSelected>>', self.select)
        self.location = tk.StringVar()
        ttk.Label(self, textvariable=self.location, wraplength=860).pack(anchor='w', pady=8)
        self.editor = ScrolledText(self, height=10, wrap='word', font=('Microsoft JhengHei UI', 12), undo=True)
        self.editor.pack(fill='both', expand=True)
        actions = ttk.Frame(self)
        actions.pack(fill='x', pady=12)
        for label, callback in [('儲存修改', self.save), ('重新載入', self.reload),
                                ('還原上次儲存', self.restore), ('帶入生成文字', self.send)]:
            ttk.Button(actions, text=label, command=callback).pack(side='left', padx=(0, 8))
        self.status = tk.StringVar(value='儲存會更新原檔；原始內容備份於 .prompt-backups。')
        ttk.Label(self, textvariable=self.status, wraplength=860).pack(anchor='w')
        if self.items:
            self.selector.current(0)
            self.select()

    def dirty(self):
        return self.editor.get('1.0', 'end-1c') != self.saved_text

    def allow_discard(self):
        return not self.dirty() or messagebox.askyesno('尚未儲存', '捨棄目前未儲存的文字修改？', parent=self)

    def display(self, value):
        self.editor.delete('1.0', 'end')
        self.editor.insert('1.0', value)
        self.saved_text = value

    def select(self, _event=None):
        if self.source and not self.allow_discard():
            self.selector.current(self.items.index((self.source.path, self.source.kind)))
            return
        path, kind = self.items[self.selector.current()]
        try:
            source = TextSource(self.root_dir, path, kind)
            value = source.load()
            self.source = source
            self.display(value)
            self.location.set(f'{path}' + (' → prompt.text' if kind == 'profile' else ''))
            self.status.set('儲存後，工作流下次載入即生效；UI 生成需勾選「使用原聲提示」。' if kind == 'profile' else
                            '測試文字儲存後可按「填入測試文字」使用；講稿可按「帶入生成文字」。')
        except Exception as exc:
            if self.source:
                self.selector.current(self.items.index((self.source.path, self.source.kind)))
            messagebox.showerror('讀取失敗', str(exc), parent=self)

    def save(self):
        try:
            self.source.save(self.editor.get('1.0', 'end-1c'))
            self.display(self.source.load())
            self.status.set('已儲存。下次生成／載入時使用新內容；可還原上次儲存。')
        except Exception as exc:
            messagebox.showerror('儲存失敗', str(exc), parent=self)

    def reload(self):
        if self.allow_discard():
            try:
                self.display(self.source.load())
            except Exception as exc:
                messagebox.showerror('讀取失敗', str(exc), parent=self)

    def restore(self):
        if self.allow_discard() and messagebox.askyesno('還原', '還原此檔案上一次儲存前的內容？', parent=self):
            try:
                self.display(self.source.restore())
                self.status.set('已還原上次儲存前的內容。')
            except Exception as exc:
                messagebox.showerror('還原失敗', str(exc), parent=self)

    def send(self):
        if self.source and self.source.kind == 'profile':
            messagebox.showinfo('原聲提示', '這是參考錄音的逐字稿。請在生成頁選擇此講者並勾選「使用原聲提示」。', parent=self)
        else:
            self.use_text(self.editor.get('1.0', 'end-1c'))
