import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt_editor import TextSource, discover


def test_profile_save_preserves_metadata_and_restore(tmp_path):
    path = tmp_path / 'profile.json'
    original = {'prompt': {'text': '原聲文字', 'file': 'prompt.wav', 'start_s': 1},
                'cadence': {'clause_s': .21}, 'voice_floor': .8}
    data = json.dumps(original, ensure_ascii=False).encode('utf-8')
    path.write_bytes(data)
    source = TextSource(tmp_path, path, 'profile')
    assert source.load() == '原聲文字'
    source.save('新的逐字稿')
    updated = json.loads(path.read_text(encoding='utf-8'))
    assert updated['prompt']['text'] == '新的逐字稿'
    updated['prompt']['text'] = original['prompt']['text']
    assert updated == original
    assert source.backup.read_bytes() == data
    assert source.restore() == '原聲文字'
    assert path.read_bytes() == data


def test_external_edit_conflict(tmp_path):
    path = tmp_path / 'test.txt'
    path.write_text('one', encoding='utf-8')
    source = TextSource(tmp_path, path, 'text')
    source.load()
    path.write_text('external edit', encoding='utf-8')
    with pytest.raises(ValueError, match='其他程式'):
        source.save('new')
    with pytest.raises(ValueError, match='其他程式'):
        source.restore()
    assert path.read_text() == 'external edit'


def test_text_utf8_and_empty_rejected(tmp_path):
    path = tmp_path / 'test.txt'
    path.write_text('測試\n第二行', encoding='utf-8-sig')
    source = TextSource(tmp_path, path, 'text')
    assert source.load() == '測試\n第二行'
    with pytest.raises(ValueError, match='空白'):
        source.save('  ')
    source.save('新測試\n第二行')
    assert source.load() == '新測試\n第二行'
    assert source.restore() == '測試\n第二行'


def test_profile_without_audio_prompt(tmp_path):
    path = tmp_path / 'profile.json'
    path.write_text('{"prompt": null}')
    with pytest.raises(ValueError, match='沒有原聲提示'):
        TextSource(tmp_path, path, 'profile').load()


def test_discovery_only_project_sources(tmp_path):
    (tmp_path / 'workflow/講稿').mkdir(parents=True)
    (tmp_path / 'workflow/講稿/script.txt').write_text('script')
    (tmp_path / 'workflow/講稿/file.wav').write_bytes(b'audio')
    (tmp_path / 'workflow/profiles/speaker').mkdir(parents=True)
    (tmp_path / 'workflow/profiles/speaker/profile.json').write_text('{}')
    items = discover(tmp_path)
    assert len(items) == 3
    assert {k for _, k in items} == {'text', 'profile'}
    assert all(p.suffix != '.wav' for p, _ in items)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows desktop UI')
def test_ui_editor_and_test_text():
    import tkinter as tk
    from voice_studio import VoiceStudio, ROOT
    root = tk.Tk()
    root.withdraw()
    app = VoiceStudio(root)
    try:
        assert len(app.tabs.tabs()) == 3
        assert app.prompt_editor.source.path == ROOT / 'prompts/test_text.txt'
        assert app.text.get('1.0', 'end').strip() == app.prompt_editor.saved_text.strip()
        app.prompt_editor.send()
        assert app.tabs.select() == str(app.tts_tab)
        assert not app.prompt_editor.dirty()
    finally:
        app.denoiser['close']()
        root.destroy()
