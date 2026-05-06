# テストのサンプル（Python）

このフォルダは、`RNX2VTX/src/` 以下のコードを対象にしたテスト例です。

## 使うテストフレームワーク

最初は依存を増やさないため、**標準ライブラリの `unittest`** だけで書きます（`pip install` 不要）。

## 実行方法

PowerShell で `RNX2VTX` フォルダに移動してから実行します。

```powershell
cd c:\Works\05.gnss-info\RNX2VTX
python -m unittest discover -s tests -p "test_*.py" -v
```

`python` が PATH に無い場合は、Python のフルパス（例：`C:\Users\...\python.exe`）で実行してください。

## 何をテストしているか

- `test_geometry_coords.py`
  - `ECEF` の加算・減算・ノルム（`L2()`）のような **明らかに正しい性質**を確認します。
- `test_geometry_transform_roundtrip.py`
  - `BLH2ECEF` → `ECEF2BLH` の往復で **元の緯度経度高度に戻る**（近い）ことを確認します。
  - 変換式が少しでも崩れていると誤差が増えるので、実装のバグ検出に効きます。

