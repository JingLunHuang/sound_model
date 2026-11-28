# 台灣藍雀單一講者語音工作流（sound_model）

以 [OpenFormosa/BlueMagpie-TTS](https://github.com/OpenFormosa/BlueMagpie-TTS)（Apache-2.0）为底座，加上單一講者聲線建立、講稿朗讀與韻律調校的完整 Windows 工作流。

[![CI](https://github.com/JingLunHuang/sound_model/actions/workflows/ci.yml/badge.svg)](https://github.com/JingLunHuang/sound_model/actions/workflows/ci.yml)

## 內容結構

| 路徑 | 內容 |
| --- | --- |
| `BlueMagpie-TTS/` | TTS 底座套件（發行版原始碼，Apache-2.0，來源 OpenFormosa） |
| `workflow/` | 單一講者工作流：建聲線、讀稿、韻律調校；`tools/` 內附 jieba、pypinyin、sherpa-onnx、parselmouth |
| `workflow/profiles/Agent主講者/` | 已訓練的聲線（含參考音檔與聲線向量） |
| `voice_model/` | 模型權重（底座、ASR、SenseVoice、WavLM、ECAPA、VAD；**Git LFS**） |
| `發行包/` | Windows x64 完整發行包與聲線 zip（**Git LFS**） |
| `規劃書/` | 語音優化規劃書（docx／pdf） |
| `開始使用.cmd` | Windows 入口：雙擊開啟中文選單 |
| `Agent的自主规划与工具开发.mp4` | 聲線來源影片（**Git LFS**） |

## 快速開始（Windows）

1. 安裝 [Git LFS](https://git-lfs.com/) 後 clone：
   ```powershell
   git lfs install
   git clone https://github.com/JingLunHuang/sound_model.git
   ```
   > LFS 物件約 20 GB。若只要程式碼，可用 `GIT_LFS_SKIP_SMUDGE=1 git clone …` 跳過大檔。
2. **還原超過 LFS 單檔上限的大檔**（GitHub LFS 拒收單檔 >2 GB，故以下兩檔以分割檔存放）：

   | 原檔 | 大小 | 分割檔 |
   | --- | --- | --- |
   | `voice_model/base/pytorch_model.bin` | 7.4 GB | `.part001`–`.part004` |
   | `發行包/台灣藍雀_單一講者工作流_Windows_x64.zip` | 9.8 GB | `.part001`–`.part006` |

   ```powershell
   .\tools\split-join.ps1 -Action join-all
   ```
   合併後會以 SHA256 驗證完整性；原檔已存在且大小相符時自動略過。
   > 底座權重也可改從 [Hugging Face](https://huggingface.co/OpenFormosa/BlueMagpie-TTS) 下載，兩者內容相同。

3. 準備 Python 3.10–3.12 虛擬環境，安裝底座：
   ```powershell
   python -m venv venv
   .\venv\Scripts\python.exe -m pip install -e .\BlueMagpie-TTS
   ```
4. 雙擊 `開始使用.cmd`，或在 `workflow/` 內用 PowerShell：
   ```powershell
   .\workflow.ps1 speak --profile 'Agent主講者' --script '.\講稿\科技時代的主人.txt'
   ```

詳細操作見 [workflow/README.md](workflow/README.md)、[調校指南](workflow/調校指南.md)、[架構與選型](workflow/架構與選型.md)。

## CI

GitHub Actions（`.github/workflows/ci.yml`）在每次 push／PR 執行：

- **Linux**：安裝 CPU 版 torch 與 `BlueMagpie-TTS`，跑套件烟雾測試（投影适配器、公開介面）。
- **Windows**：跑工作流測試（分稿、繁簡校對、停頓計算、命令列解析）。工作流的繁簡轉換使用 Windows API，故必須在 Windows runner 執行。

測試不需模型權重，CI 不下載 LFS 物件。本機執行：

```powershell
.\venv\Scripts\python.exe -m pytest BlueMagpie-TTS\tests\test_release_smoke.py workflow\tests -q -o addopts=""
```

## 授權與來源

- `BlueMagpie-TTS/` 與其 vendored VoxCPM2 程式碼：Apache-2.0，來源 [OpenFormosa/BlueMagpie-TTS](https://github.com/OpenFormosa/BlueMagpie-TTS)，模型權重來源 [Hugging Face](https://huggingface.co/OpenFormosa/BlueMagpie-TTS)。
- `workflow/tools/` 內附第三方套件依各自授權（jieba MIT、pypinyin MIT、sherpa-onnx Apache-2.0、Praat/parselmouth GPL）。
- 聲線與影片內容之權利由仓库擁有者負責；使用他人聲音請先取得授權。
