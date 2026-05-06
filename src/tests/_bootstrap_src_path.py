"""
テストから `src/` 配下のパッケージを import できるようにするための最小ブートストラップ。

pytest 等を導入しない前提で、unittest からも確実に動くように `sys.path` を調整する。
"""

from __future__ import annotations

import sys
from pathlib import Path


def bootstrap_src_path() -> None:
    """
    `src/` を `sys.path` に追加して `import rnx2vtx` を可能にする。

    テストの配置（例：`src/tests`）が変わっても動くように、
    親ディレクトリを辿って `rnx2vtx/` パッケージが存在する場所を `src` とみなす。
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "rnx2vtx").is_dir():
            src = parent
            if str(src) not in sys.path:
                sys.path.insert(0, str(src))
            return
    raise RuntimeError(f"failed to locate src directory for imports from: {here}")

