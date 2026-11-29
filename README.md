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

## Voice Studio 桌面 UI

雙擊根目錄的 `VoiceStudio.cmd` 開啟。使用專案 `.venv`，不需瀏覽器或 API。

第一次使用桌面 UI，請先依上方步驟準備模型，再於專案根目錄建立環境：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .\BlueMagpie-TTS soundfile
.\VoiceStudio.cmd
```

桌面 UI 使用 Windows 與 Python 內建 Tkinter。降噪另需 FFmpeg 和 ffprobe，請自行安裝到 PATH，或把兩個執行檔放入專案 `bin/`；PR 不包含執行檔。只用降噪時，也可執行 `py mic_denoise.py`。

- **文字轉語音**：貼上文字或匯入 UTF-8 TXT / Markdown；可調整 CFG、取樣步數、種子、推論裝置與講者聲線。內建測試文字。單次上限 500 字，自動按標點切分，超過 80 字再分段。
- **結果**：完成後可播放、另存 WAV，或按「送到降噪」。每次工作存於 `outputs/時間_識別碼/`，內含 `input.txt`、`generation.log` 與成功生成的 `speech.wav`。
- **音訊降噪**：整合 `mic_denoise.py`，選擇既有錄音／影片，調整降噪強度、噪音底限、低切與自動追蹤，支援原音及降噪試聽、輸出與取消。這個頁籤處理檔案，沒有即時麥克風錄音功能。
- **提示詞／講稿**：編輯 `prompts/test_text.txt`、各講者 `profile.json` 的 `prompt.text`，以及 `workflow/講稿/` 下的 TXT／Markdown。可儲存、重新載入、還原上次儲存或將講稿帶入生成文字。儲存前備份位於 `.prompt-backups/`；若原檔被其他程式修改，需重新載入，避免覆寫。
- **原聲提示生效方式**：在生成頁選擇講者，勾選「使用原聲提示」。程式會把儲存的 `prompt.text` 及其音檔一同傳入模型；獨立工作流亦會在下次載入講者時讀取新值。逐字稿必須對應原聲音檔，不能當作自由語氣指令使用。專案沒有通用 system prompt。沒有原聲提示的講者需先透過工作流建立提示。
- **效能**：本機預設 CPU。每次生成會重新載入模型；載入可能需數分鐘，可取消。GTX 1050 2 GB 顯存不足以載入此模型。

FFmpeg 與 ffprobe 放在 `bin/`，也可使用 PATH 中的版本。`mic_denoise.py` 仍可獨立執行。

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
