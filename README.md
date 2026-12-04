# 溶接欠陥検出デバイス（Jetson Orin Nano Super）

仮付け溶接の良否を AI でその場で判定する、単体で動く小型デバイスです。
Jetson Orin Nano Super 上で YOLO11 系の自前学習モデルを TensorRT で高速推論し、
カメラ映像に対してリアルタイムに **OK / NG** を表示します。
5インチタッチモニタと深度カメラを組み合わせ、電源を入れるだけで使える
「道具」として仕上げました。

![タッチUI](docs/ui.png)

## 特徴

- **リアルタイム判定**: TensorRT FP16 で GPU 推論 平均 7.5ms、end-to-end でも約 21ms/フレーム
- **タッチUI**: 800×480 の小型タッチパネル向けに設計した大きな判定表示とボタン。電源ONで自動起動
- **深度カメラ対応**: Orbbec Gemini 215 を接続。カラー映像で判定し、将来的には深度でビード高さの測定も狙っています
- **記録が残る**: 判定結果は画像と CSV ログに自動保存され、履歴をその場で確認できます

## 判定ルール

- NG が1件でもあれば **NG**
- OK のみなら **OK**
- 検出ゼロは **検出なし**（OKとは言いません）

## ハードウェア

| 要素 | 内容 |
|---|---|
| 本体 | Jetson Orin Nano SUPER 4GB（JetPack 6.2.1 / L4T R36.4.4、MAXN_SUPER） |
| モニタ | Waveshare 5inch HDMI LCD (H)（800×480、静電容量タッチ） |
| カメラ | Orbbec Gemini 215（USB 接続、カラー 1280×720 を使用） |
| 電源 | モバイルバッテリー（UGREEN PB552）＋ USB PD トリガー（20V）でポータブル運用可 |
| モデル | YOLO11m・自前学習（クラス **OK / NG**、入力 640×640） ※学習済みモデルファイルはこのリポジトリには含まれていません |

## 仕組み

- ONNX モデルを TensorRT FP16 エンジンに変換して推論（`best_yolo11.onnx` → `best_yolo11_fp16.engine`、約43MB）
- 前処理は学習時と同一条件: 640×640 へリサイズ（レターボックスなし）、score = objectness × class prob、閾値 0.25、NMS IoU 0.45
- カメラは「カラー映像が取れるノード」を自動検出します。Gemini のような複合デバイスでも、
  抜き差ししても、再設定なしで追従します

## 使い方

```bash
python3 weld_detect.py image  <画像パス>      # 1枚だけ判定
python3 weld_detect.py images <フォルダ>      # フォルダ内をまとめて判定
python3 weld_detect.py device                 # デバイスモード (タッチUI + カメラ)
python3 weld_detect.py device --source <画像>  # カメラなしでUIの動作確認
```

- 結果画像: `~/weld/results/`（検出枠＋判定バナー付き）
- 判定ログ: `~/weld/logs/results.csv`（timestamp, source, verdict, n_ok, n_ng, max_score, infer_ms, image）

## デバイスモードの構成

- systemd サービス `weld-device` が起動時にアプリを自動起動
- 自動ログイン＋ `kiosk.sh` で Firefox が UI を全画面（キオスク）表示。電源ON → UI 表示まで無操作
- UI はブラウザからも開けます（`http://<JetsonのIP>:8080/`）。スマホからも同じ画面が見られます

```
~/weld/
  models/  best_yolo11.onnx / best_yolo11_fp16.engine
  app/     weld_detect.py / ui.html
  results/ 判定済み画像
  logs/    results.csv
```

## セットアップの要点

```bash
# TensorRT エンジンのビルド（Orin Nano 4GB で約14分）
/usr/src/tensorrt/bin/trtexec --onnx=models/best_yolo11.onnx --saveEngine=models/best_yolo11_fp16.engine --fp16
```

- CUDA 呼び出しは `cuda-python==12.6.2` を使用（13.x は CUDA 12.6 環境で import できません）
- systemd への登録は同梱の `weld-device.service` を参照

## ハマりどころメモ

- **EDID**: DP→HDMI 変換経由だとモニタの EDID 読み取りが起動ごとに外れることがあります。
  パネルの実 EDID をファイルに保存し、xorg.conf の `CustomEDID` で固定すると安定します。
  なお、このパネルは Jetson 側では DFP-1（DP-1）として認識されます
- **ブラウザ**: L4T では snap 版 Chromium が snap-confine の制約で起動できなかったため、
  公式 tarball の Firefox を使用しています
- **CUDA コンテキスト**: スレッドごとに必要なので、推論は呼ぶ側スレッドで
  `cuCtxSetCurrent` し直し、ロックで直列化しています

## 今後の課題

- 実物の仮付け溶接写真での検出精度の検証
- Gemini の深度情報を使ったビード高さの計測
- ケースの製作（モニタ＋カメラ側と、本体＋バッテリー側の分離型を検討中）

## ライセンス

個人の趣味プロジェクトです。コードは学習・参考用途でご覧ください。
学習済みモデルと、その学習に使った画像は含まれていません。

利用している第三者ソフトウェア（OpenCV、NumPy、TensorRT など）のライセンスは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) にまとめています。
