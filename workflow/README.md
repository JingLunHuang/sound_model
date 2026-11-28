# 台灣藍雀單一講者工作流

**先雙擊專案最外層的「開始使用.cmd」。** 選單會顯示可用聲線，並一步步詢問影片或講稿。可以直接把檔案從檔案總管拖進視窗，再按 Enter。[開啟中文選單](../開始使用.cmd)

| 想做的事 | 在選單怎麼選 | 完成後去哪裡找 |
| --- | --- | --- |
| 用已訓練好的聲音讀一份新稿 | 選 **1**，選 `Agent主講者`，再給講稿 | `workflow\runs\本次輸出\旁白.wav` |
| 從另一支影片建立聲線 | 選 **2**，給影片並取一個新聲線名稱 | `workflow\profiles\新聲線名稱\` |
| 從影片建聲線，接著讀稿 | 選 **3**，依序給影片、聲線名稱和講稿 | 同時產生上述聲線與旁白 |

講稿可用 UTF-8 的 TXT 或 Markdown。Markdown 標題用來劃分章節，正文依原稿朗讀。多人影片請輸入目標講者獨自說話的時間，例如 `00:02:34`。單一講者可按 Enter 自動選取。音軌編號從 1 開始。選單中的相對檔案路徑從 `workflow` 資料夾算起。

## 搬到另一台電腦

第一次使用時，將**完整 Windows x64 發行包**解壓到可寫入的資料夾，雙擊解壓出的 `開始使用.cmd`。完整包內附 CPU 版 Python 執行環境、FFmpeg、台灣藍雀底座與現有聲線。`runtime`、`BlueMagpie-TTS`、`voice_model`、`workflow` 和啟動檔要放在同一層。

若另一台電腦已有相同工作流，只需將 `Agent主講者_聲線.zip` 解壓至該份工作流的 `workflow\profiles\`，讓 `profile.json` 位於 `profiles\Agent主講者\` 下。現有聲線可直接讀稿。重新從影片選講者時才需要原始影片。

## 用 PowerShell 操作

在你正在使用的那份 **`workflow` 資料夾**開啟 PowerShell。下列路徑請換成自己的檔案。命令列適合批次使用，也會顯示模型載入及辨識細節。

```powershell
# 替影片中的目標講者建立聲線
.\workflow.ps1 fit --video 'D:\素材\訪談.mp4' --profile '訪談主講者' --speaker-at '00:02:34'

# 讓剛建好的聲線讀新稿
.\workflow.ps1 speak --profile '訪談主講者' --script 'D:\稿件\新稿.txt'
```

現有聲線和原稿可直接用這一行。每次產生新的輸出資料夾，只交付一份 48 kHz、16 位元、單聲道的 `旁白.wav`。畫面會顯示完整路徑。

```powershell
.\workflow.ps1 speak --profile 'Agent主講者' --script '.\講稿\科技時代的主人.txt'
```

`run` 可在一行內接續 `fit` 和 `speak`。`--audio-track 2` 選第二條音軌，`--text` 可直接帶入短文，`--name` 可設定新的成品資料夾名稱。`doctor` 檢查本機環境。以相同影片內容、音軌和講者時間重跑 `fit`，會沿用原來那份聲線。

## 從哪裡讀程式

依照一段語音的處理順序閱讀即可。主要流程集中在 `workflow\app`。

| 工作 | 程式入口 |
| --- | --- |
| 收影片和講稿，決定要建聲線或朗讀 | [workflow.py](workflow.py) 的 `execute()` 是共同入口。[app/menu.py](app/menu.py) 負責互動選單。 |
| 從影片建立聲線 | [app/enrollment.py](app/enrollment.py) 的 `fit_profile()` 選出單一講者、量測節奏，儲存聲線。 |
| 決定講稿怎麼分句、同一個詞哪次要強調 | `prepare_groups()` 保留原文順序，`plan_focus()` 依語境標記重音，`continuation_gap()` 計算句間停頓。[app/manuscript.py](app/manuscript.py) |
| 用同一聲線讀完整篇稿 | `speak()` 合成各段、校對讀音、重讀有疑點的段落，最後合併成一個 WAV。[app/narration.py](app/narration.py) |
| 控制每一段的讀法 | [app/synthesis.py](app/synthesis.py) 呼叫底座，[app/speech_selection.py](app/speech_selection.py) 用轉寫和音色篩選合成候選。 |
| 調重音、停頓和音節銜接 | `contextual_prosody.py` 依時間戳調整局部音高與時長，`speech_audio.py` 量測音量和首尾空白。[韻律處理](app/contextual_prosody.py) · [波形處理](app/speech_audio.py) |
| 尋找共用權重、工具和輸出位置 | [app/runtime.py](app/runtime.py) 集中管理相對路徑，並呼叫 FFmpeg 擷取音軌。 |

要改現有聲線的說話方式，先複製聲線，再從副本的 `profile.json` 調整停頓。[微調順序與範例](調校指南.md)

想看聲線如何接進台灣藍雀、各層可以改什麼，以及哪些 GitHub 方法值得評估，可從架構指南開始。[模型架構與 GitHub 選型](架構與選型.md)

## 目前的檔案

| 內容 | 位置 |
| --- | --- |
| 已訓練的聲線 | [Agent主講者](profiles/Agent主講者/) |
| 台灣藍雀共用權重 | [voice_model/base](../voice_model/base/) |
| 原稿 | [科技時代的主人.txt](講稿/科技時代的主人.txt) |
| 正式成品 | [科技時代的主人・旁白.wav](runs/科技時代的主人_自然講述版/旁白.wav) |
