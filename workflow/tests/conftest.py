"""讓測試直接匯入 workflow 與 app，並沿用隨附的分詞工具路徑。"""

import sys
from pathlib import Path

WORKFLOW_DIR = Path(__file__).resolve().parents[1]
if str(WORKFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_DIR))
