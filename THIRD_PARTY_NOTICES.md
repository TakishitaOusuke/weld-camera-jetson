# サードパーティ ソフトウェアとライセンス

このプロジェクトは、以下の第三者ソフトウェアを Jetson 上の実行環境で利用します。いずれもこのリポジトリには同梱されておらず、デバイス側にインストールされたものを使います。各ライセンスの条件はそれぞれの提供元の定めに従います。

## OpenCV

- 提供元: OpenCV team（https://opencv.org）
- ライセンス: **Apache License 2.0**（[licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)）

## NumPy

- 提供元: NumPy Developers（https://numpy.org）
- ライセンス: **BSD 3-Clause License**（[licenses/BSD-3-Clause.txt](licenses/BSD-3-Clause.txt)）

## cuda-python

- 提供元: NVIDIA Corporation
- ライセンス: **Apache License 2.0**（[licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)）

## TensorRT / CUDA

- 提供元: NVIDIA Corporation
- ライセンス: NVIDIA の proprietary ライセンス（JetPack に含まれ、NVIDIA の利用条件に従います。再配布はしていません）

## 学習済みモデルについて

推論に使う学習済みモデル（`best_yolo11.onnx`）はこのリポジトリに含まれていません（`.gitignore` で除外）。このモデルは Ultralytics の YOLO11 で学習したもので、利用・再配布には Ultralytics のライセンス（AGPL-3.0、https://ultralytics.com/license）の条件が適用されます。
