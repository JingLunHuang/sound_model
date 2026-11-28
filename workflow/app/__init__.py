"""單一講者工作流。enrollment 建聲、manuscript 分稿、narration 讀稿。"""

# 直接匯入任何子模組時，也先登錄工作流隨附的分詞工具和模型套件路徑。
from . import runtime as _runtime
