# RNX2VTX 設定（JSON）README

このフォルダには、処理を分割して実行できるように **複数の JSON 設定例**を置きます。

- `common.example.json`: 共有パラメータ（信号定義・配列上限など）
- `slant_prepare.example.json`: `slant_prepare`（バイアスあり STEC 導出側）のパラメータ
- `bias_solve.example.json`: `bias_solve`（バイアス／VTEC 推定側）のパラメータ

`pipeline` を作る場合は、これらを読み込んで内部の `Settings` に渡します（マージ規則は実装で決める。推奨は **共通→個別で上書き**）。

---

## `common.example.json`

### JSON オブジェクト構成

```json
{
  "profile": {
    "title": "string",
    "description": "string",
    "tags": ["string", "..."]
  },
  "arrays": {
    "max_record": 0,
    "max_arc_segments": 0,
    "max_satellite": 0,
    "max_gps": 0,
    "max_glonass": 0,
    "max_galileo": 0,
    "max_qzss": 0
  },
  "signals": {
    "gps":     { "f1_hz": 0, "p1_obs": "string", "l1_obs": "string", "f2_hz": 0, "p2_obs": "string", "l2_obs": "string" },
    "glonass": { "f1_base_hz": 0, "f1_delta_hz": 0, "p1_obs": "string", "l1_obs": "string", "f2_base_hz": 0, "f2_delta_hz": 0, "p2_obs": "string", "l2_obs": "string" },
    "galileo": { "f1_hz": 0, "p1_obs": "string", "l1_obs": "string", "f2_hz": 0, "p2_obs": "string", "l2_obs": "string" },
    "qzss":    { "f1_hz": 0, "p1_obs": "string", "l1_obs": "string", "f2_hz": 0, "p2_obs": "string", "l2_obs": "string" }
  }
}
```

### 各項目の意味

- `profile`
  - `title`: 設定の表示名（ログ・GUI 用）
  - `description`: 説明（任意）
  - `tags`: 検索・分類用のタグ（任意）
- `arrays`
  - `max_record`: 1 観測ファイルで扱う「レコード」上限（旧コード互換の配列確保用）
  - `max_arc_segments`: 弧（arc）バッファの最大長（エポック数単位）
  - `max_satellite`: 同時に扱う衛星数上限
  - `max_gps` / `max_glonass` / `max_galileo` / `max_qzss`: 星座別の最大衛星数（内部配列の上限）
- `signals`
  - 周波数は **Hz**。
  - 観測タイプ（例 `C1C`, `L1C`）は **RINEX の観測コード**。
  - `gps`,
    - `f1_hz` / `f2_hz`: L1/L2 搬送波周波数
    - `p1_obs` / `p2_obs`: コード観測（擬似距離）の観測タイプ
    - `l1_obs` / `l2_obs`: 搬送波位相の観測タイプ
  - `glonass`
    - `f1_base_hz` / `f2_base_hz`: 基本周波数
    - `f1_delta_hz` / `f2_delta_hz`: スロット（周波数チャネル）あたりの周波数差
    - 実効周波数は概念的に `f_base + slot * f_delta`（slot は別途定義）

---

## `slant_prepare.example.json`

### JSON オブジェクト構成

```json
{
  "profile": {
    "title": "string",
    "description": "string",
    "tags": ["string", "..."]
  },
  "epochs_per_day": 0,
  "arcs": {
    "zenith_threshold_deg": 0.0,
    "null_threshold_epochs": 0,
    "tec_threshold_tecu": 0.0,
    "valid_data_length_epochs": 0,
    "rotation_threshold": 0.0
  }
}
```

### 各項目の意味

- `epochs_per_day`
  - 1 日あたりのエポック本数（例：30 秒刻みなら 2880）
- `arcs`
  - 弧（arc）を切り出すための閾値群
  - `zenith_threshold_deg`: 天頂角（あるいは仰角）ゲートの閾値（解釈は実装で定義）
  - `null_threshold_epochs`: 欠損（NULL）許容の閾値（エポック数）
  - `tec_threshold_tecu`: サイクルスリップ検出等に用いる TEC 差分の閾値（TECU）
  - `valid_data_length_epochs`: 弧として採用する最小有効点数（エポック数）
  - `rotation_threshold`: 旧設定の ROT 由来の閾値（用途は実装で確定）

---

## `bias_solve.example.json`

### JSON オブジェクト構成

```json
{
  "profile": {
    "title": "string",
    "description": "string",
    "tags": ["string", "..."]
  },
  "observ": ["gps", "glonass", "galileo", "qzss"],
  "numerical": {
    "bias_solve_lsqr": {
      "atol": 0.0
    }
  },
  "epoch_step_indices": 0,
  "ipp": {
    "ipp_height_km": 0.0,
    "ipp_inferior_km": 0.0,
    "ipp_superior_km": 0.0
  },
  "grid": {
    "lat": { "edges_deg": [0.0, 0.0, "..."] },
    "lon": { "edges_deg": [0.0, 0.0, "..."] }
  }
}
```

### 各項目の意味

- `observ`
  - 推定（solve）に含める星座のリスト。`signals` 側と整合が必要。
- `numerical.bias_solve_lsqr.atol`
  - 疎最小二乗 `lsqr` の許容誤差（absolute tolerance）。
- `epoch_step_indices`
  - `bias_solve` に載せる時間間引きの刻み（エポック索引のステップ）。
  - 例：2880 本/日で `40` なら `0, 40, 80, ...` のような索引を使用する想定。
- `ipp`
  - `ipp_height_km`: 薄い殻モデル等で使う IPP 高度（km）
  - `ipp_inferior_km` / `ipp_superior_km`: 追加制約や探索で上下を持たせる場合の下限・上限（km）
- `grid`
  - `lat.edges_deg` / `lon.edges_deg`: 格子境界（deg）。単調増加の配列。
  - セル数は `len(edges_deg) - 1`（緯度・経度それぞれ）。

---

## 推奨チェック（ロード後）

- `epochs_per_day` が 1 日の定義と整合していること（例：30 秒刻みなら 2880）。
- `grid.*.edges_deg` が単調増加で、要素数が 2 以上であること。
- `arrays.*` が正の整数であること。
- `signals` の観測タイプが、対象 RINEX バージョンで実在すること（実装フェーズで検証）。

