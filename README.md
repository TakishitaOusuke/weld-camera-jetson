# 溶接欠陥検出デバイス（Jetson Orin Nano Super）

2026-11-30 構築。12/14 プロジェクト発表会の「溶接欠陥検出デバイス」を、
既存のブラウザ版 ONNX アプリ（GitHub `TakishitaOusuke/tack_weld_beta.github.io`）から
Jetson 実機デバイスへ移植したもの。

## 構成

| 要素 | 内容 |
|---|---|
| ハード | Yahboom Jetson Orin Nano SUPER 4GB（JetPack 6.2.1 / L4T R36.4.4、MAXN_SUPER、<JetsonのIP>） |
| モデル | `best.onnx`（YOLOv5系・自前学習、クラス **OK / NG**、入力 640×640）※Google Drive 保管分（2025-08-13、Webアプリと同日）が正本 |
| エンジン | TensorRT 10.3 FP16（`best_fp16.engine`、16.2MB）。ビルドに約12分（Orin Nano 4GB） |
| 推論性能 | GPU推論 平均 **7.5ms**（trtexec実測）／ Python経由の end-to-end 約 **21ms**（前処理・NMS込み） |
| アプリ | `~/weld/app/weld_detect.py`（Jetson上）。前処理・閾値はWeb版に一致：リサイズ640（レターボックスなし）、score = objectness×class prob、閾値 0.25、NMS IoU 0.45 |

## 判定ルール

- NG が1件でもあれば **NG**
- OK のみなら **OK**
- 検出ゼロは **検出なし**（OKとは言わない）

## 使い方（Jetson上）

```bash
cd ~/weld/app
python3 weld_detect.py image  <画像パス>     # 1枚判定
python3 weld_detect.py images <フォルダ>     # まとめて判定
python3 weld_detect.py device                # デバイスモード (タッチUI + カメラ)
python3 weld_detect.py device --source <画像> # カメラなしでUIの動作確認
```

- 結果画像：`~/weld/results/`（検出枠＋下部に VERDICT バナー。画像内表記は OpenCV フォントの制約で英語）
- 判定ログ：`~/weld/logs/results.csv`（timestamp, source, verdict, n_ok, n_ng, max_score, infer_ms, image）

## デバイスモード（タッチモニタ一体型）

5インチ級タッチモニタ（800×480想定・横向き）で単体動作する構成。

- **常駐**：systemd サービス `weld-device` が起動時に `device` モードを自動起動（`systemctl status weld-device`）。
- **UI**：`http://localhost:8080/`（`ui.html`）。左にカメラ映像、右に大きな判定表示（OK=青／NG=赤）と
  「判定する」ボタン（高さ84px）、OK/NG/判定数カウンタ、「写真から判定」（ファイル選択→判定）、「履歴」（サムネイル付き一覧）。
  縦向きでは自動で縦レイアウトに切替。スマホ等のブラウザから `http://<JetsonのIP>:8080/` でも同じUIが見える
  （ただし自宅ルーターは Wi-Fi→有線を隔離しているため、現状は Jetson 本体の画面か有線側からのみ到達可）。
- **キオスク**：gdm 自動ログイン（haru）を有効化済み。ログイン時の autostart
  （`~/.config/autostart/weld-kiosk.desktop` → `~/weld/kiosk.sh`）でブラウザが
  `--kiosk` で UI を全画面表示する。電源ON→自動ログイン→UI表示まで実機検証済み（2026-11-30）。
- **ブラウザは Firefox**（公式 aarch64 tarball、`/home/haru/firefox`、専用プロファイル `~/weld/ffprofile`）。
  snap 版 Chromium は L4T カーネルで snap-confine の capability エラーにより起動不可だったため不採用
  （snap 自体はインストール済みだが使わない）。Firefox 初回の利用規約ダイアログは
  `browser.terms_of_use.version` 等の user.js 設定＋ `~/firefox/distribution/policies.json` で抑止済み。
- モニタ実解像度は **800×480**（WaveShare 5inch HDMI LCD (H)、スケーラ RTD2660、タッチは USB 0eef:0005 で標準認識）。
- **表示出力の割り当て（重要）**：パネルは Jetson の **DFP-1**（xrandr 名 DP-1、Internal TMDS）に DP→HDMI ケーブルで接続。
  DFP-0 は素の DP ソケットで、こちらは未接続。sysfs の DP-1 status は disconnected と出ることがあるが信用しない
  （判定は xrandr / Xorg ログで行う）。
- **EDID 固定**：変換ケーブル越しの EDID 読み取りは起動ごとに外れることがある（2026-11-30 13:58 の再起動で実際に外れて
  No Signal 化した）。対策としてパネルの実 EDID（256B）を `/etc/X11/weld-edid.bin` に保存し、`/etc/X11/xorg.conf` の
  Tegra0 に `ConnectedMonitor "DFP-1"` + `CustomEDID "DFP-1:/etc/X11/weld-edid.bin"` を設定済み
  （変更前のバックアップは `/etc/X11/xorg.conf.bak-weld`）。`~/weld/kiosk.sh` でも `xrandr --output DP-1 --mode 800x480` で固定。
  ※ 間違って DFP-0 を強制すると空の端子に出力して真っ暗になる（2026-11-30 に実際に踏んだ）。
- 画面ロック／スクリーンセーバは無効化済み（gsettings: lock-enabled=false、idle-delay=0、sleep-inactive-ac-type='nothing' 等）。

注意：CUDA コンテキストはスレッド毎のため、`infer()` は呼ぶ側スレッドで
`cuCtxSetCurrent` し直し＋ロックで直列化している（device モードの複数スレッド対策）。

## Jetson上の配置

```
~/weld/
  models/  best.onnx / best_fp16.engine
  app/     weld_detect.py
  samples/ テスト画像置き場
  results/ 判定済み画像
  logs/    results.csv / trtexec.log
```

## 環境メモ

- CUDA 呼び出しは `cuda-python==12.6.2`（`--user` インストール）。13.x は CUDA 12.6 環境で import 失敗するため不可。
- trtexec は PATH になく `/usr/src/tensorrt/bin/trtexec` を使う。
- エンジン再ビルド：`trtexec --onnx=models/best.onnx --saveEngine=models/best_fp16.engine --fp16`

## 未検証（2026-11-30 時点）

- 実物の仮付け溶接写真での検出確認（パイプライン自体は箱写真で完走確認済み。判定「検出なし」）
- USBカメラ実機テスト（Jetson にカメラ未接続。`/dev/video*` なし）
