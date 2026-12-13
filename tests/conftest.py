"""pytest 共通設定。

リポジトリ直下を import パスに追加し、未インストールのクローンでも
`import tagger_engine` が通るようにする（CI では `pip install -e .` 済み）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
