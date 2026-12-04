#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
溶接欠陥検出デバイス — Jetson Orin Nano Super 推論アプリ

モデル: best_yolo11.onnx (YOLO11m, Ultralytics) を TensorRT FP16 エンジン化したもの。
(旧モデル best.onnx = YOLOv5系は models/ に温存してある)
前処理・後処理:
  - 入力: 画像を 640x640 にリサイズ (レターボックスなし), RGB, /255, CHW
  - 出力: output0 [1, 7, 8400] = x, y, w, h, P(ok), P(worning), P(ng) (objectness なし)
  - score = class_prob そのもの, 閾値 0.25, NMS IoU 0.45
  - クラス1 (worning) は実ラベル0件の未使用クラスのため選出対象から除外し、
    内部的には ok -> OK (0), ng -> NG (1) の2クラスとして扱う

使い方:
  python3 weld_detect.py image  <画像パス>          # 1枚判定 (結果画像+CSVログ保存)
  python3 weld_detect.py images <フォルダ>          # フォルダ内まとめて判定
  python3 weld_detect.py device [--cam -1]          # デバイスモード (タッチUI + カメラ自動検出)
  python3 weld_detect.py device --source <画像パス> # カメラの代わりに静止画で動作確認
デバイスモードのUI: http://<JetsonのIP>:8080/ (5インチタッチモニタ想定, キオスク表示)

判定ルール:
  NG が1件でもあれば "NG" / OK のみなら "OK" / 検出ゼロなら "検出なし"
"""
import argparse
import csv
import io
import json
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import tensorrt as trt
from cuda import cuda

BASE = os.path.expanduser("~/weld")
ENGINE_PATH = os.path.join(BASE, "models", "best_yolo11_fp16.engine")
RESULT_DIR = os.path.join(BASE, "results")
LOG_PATH = os.path.join(BASE, "logs", "results.csv")
UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html")
CLASS_NAMES = ["OK", "NG"]
COLORS = {"OK": (255, 157, 52), "NG": (60, 76, 231)}  # BGR: Web版の青/赤に相当
CONF_TH = 0.25
IOU_TH = 0.45
INPUT_W = INPUT_H = 640


def check(res):
    err = res[0] if isinstance(res, tuple) else res
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA error: {err}")


class TRTDetector:
    def __init__(self, engine_path=ENGINE_PATH):
        err, = cuda.cuInit(0)
        check(err)
        err, self.ctx = cuda.cuCtxCreate(0, 0)
        check(err)
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.tensors = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            err, dptr = cuda.cuMemAlloc(nbytes)
            check(err)
            self.tensors[name] = {
                "shape": shape, "dtype": dtype, "nbytes": nbytes,
                "dptr": dptr, "host": np.empty(shape, dtype=dtype),
                "input": self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT,
            }
            self.context.set_tensor_address(name, int(dptr))
        err, self.stream = cuda.cuStreamCreate(0)
        check(err)
        self.lock = threading.Lock()
        self.in_name = [n for n, t in self.tensors.items() if t["input"]][0]
        self.out_name = [n for n, t in self.tensors.items() if not t["input"]][0]
        # ウォームアップ (初回推論の遅延を計測から外す)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(3):
            self.infer(dummy)

    def infer(self, img_bgr):
        """BGR画像(numpy) -> (detections, 推論ms)  detections: [(class_id, score, x1,y1,x2,y2) 画素座標]
        CUDAコンテキストはスレッド毎なので、呼ぶ側のスレッドで current にし直す。"""
        with self.lock:
            return self._infer_locked(img_bgr)

    def _infer_locked(self, img_bgr):
        check(cuda.cuCtxSetCurrent(self.ctx))
        h0, w0 = img_bgr.shape[:2]
        resized = cv2.resize(img_bgr, (INPUT_W, INPUT_H))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        t_in = self.tensors[self.in_name]
        np.copyto(t_in["host"], blob)
        check(cuda.cuMemcpyHtoDAsync(t_in["dptr"], t_in["host"].ctypes.data,
                                     t_in["nbytes"], self.stream))
        t0 = time.perf_counter()
        ok = self.context.execute_async_v3(int(self.stream))
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")
        t_out = self.tensors[self.out_name]
        check(cuda.cuMemcpyDtoHAsync(t_out["host"].ctypes.data, t_out["dptr"],
                                     t_out["nbytes"], self.stream))
        check(cuda.cuStreamSynchronize(self.stream))
        ms = (time.perf_counter() - t0) * 1000.0
        return postprocess(t_out["host"][0], w0, h0), ms


def postprocess(data, w0, h0):
    """YOLO11形式 [7, 8400] -> NMS済み検出リスト (元画像の画素座標)
    行: 0:x中心 1:y中心 2:幅 3:高さ 4:P(ok) 5:P(worning) 6:P(ng)
    worning は未使用クラス (実ラベル0件) のため除外し、ok / ng のみで判定する。"""
    p_ok = data[4]
    p_ng = data[6]
    is_ng = p_ng > p_ok
    score = np.maximum(p_ok, p_ng)
    idx = np.where(score >= CONF_TH)[0]
    if idx.size == 0:
        return []
    bw = data[2, idx]
    bh = data[3, idx]
    x1 = data[0, idx] - bw / 2
    y1 = data[1, idx] - bh / 2
    boxes = np.stack([x1, y1, bw, bh], axis=1).astype(np.float32)
    sc = score[idx]
    cls_id = is_ng[idx].astype(int)  # 内部表現: 0=OK, 1=NG
    idxs = cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), CONF_TH, IOU_TH)
    dets = []
    sx, sy = w0 / INPUT_W, h0 / INPUT_H
    for i in np.array(idxs).flatten():
        bx, by, bw2, bh2 = boxes[i]
        dets.append((int(cls_id[i]), float(sc[i]),
                     bx * sx, by * sy, (bx + bw2) * sx, (by + bh2) * sy))
    return dets


def verdict_of(dets):
    names = {CLASS_NAMES[c] for c, *_ in dets}
    if "NG" in names:
        return "NG"
    if "OK" in names:
        return "OK"
    return "検出なし"


def detail_of(dets):
    if not dets:
        return "検出なし"
    return ", ".join(f"{CLASS_NAMES[c]} {s * 100:.0f}%" for c, s, *_ in
                     sorted(dets, key=lambda d: -d[1])[:3])


def draw(img, dets, verdict, ms=None):
    out = img.copy()
    for cls_id, score, x1, y1, x2, y2 in dets:
        name = CLASS_NAMES[cls_id]
        color = COLORS[name]
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
        label = f"{name} {score * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (int(x1), int(y1) - th - 8), (int(x1) + tw + 4, int(y1)), color, -1)
        cv2.putText(out, label, (int(x1) + 2, int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    banner = {"OK": (255, 157, 52), "NG": (60, 76, 231)}.get(verdict, (128, 128, 128))
    # OpenCVの標準フォントは日本語を描けないため、画像内表記は英語にする
    disp = {"OK": "OK", "NG": "NG", "検出なし": "NO DETECTION"}.get(verdict, verdict)
    text = f"VERDICT: {disp}" + (f"  ({ms:.1f} ms)" if ms is not None else "")
    cv2.rectangle(out, (0, out.shape[0] - 34), (out.shape[1], out.shape[0]), banner, -1)
    cv2.putText(out, text, (10, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def log_result(source, verdict, dets, ms, image=""):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "source", "verdict", "n_ok", "n_ng",
                        "max_score", "infer_ms", "image"])
        n_ok = sum(1 for c, *_ in dets if CLASS_NAMES[c] == "OK")
        n_ng = sum(1 for c, *_ in dets if CLASS_NAMES[c] == "NG")
        w.writerow([datetime.now().isoformat(timespec="seconds"), source, verdict,
                    n_ok, n_ng, f"{max((s for _, s, *_ in dets), default=0):.3f}",
                    f"{ms:.1f}", image])


def read_history(limit=50):
    if not os.path.exists(LOG_PATH):
        return []
    rows = []
    with open(LOG_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "time": (r.get("timestamp") or "")[5:16].replace("T", " "),
                "verdict": r.get("verdict") or "",
                "n_ok": int(r.get("n_ok") or 0),
                "n_ng": int(r.get("n_ng") or 0),
                "max_score": float(r.get("max_score") or 0),
                "image": r.get("image") or "",
            })
    return list(reversed(rows))[:limit]


def read_counts():
    counts = {"ok": 0, "ng": 0, "all": 0}
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                counts["all"] += 1
                if r.get("verdict") == "OK":
                    counts["ok"] += 1
                elif r.get("verdict") == "NG":
                    counts["ng"] += 1
    return counts


def judge_and_save(det, img, source):
    """1フレーム判定して結果画像とログを保存。(verdict, detail, saved_name, ms) を返す"""
    dets, ms = det.infer(img)
    v = verdict_of(dets)
    os.makedirs(RESULT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_{source}.jpg"
    cv2.imwrite(os.path.join(RESULT_DIR, name), draw(img, dets, v, ms))
    log_result(source, v, dets, ms, image=name)
    return v, detail_of(dets), name, ms


def run_image(det, path):
    img = cv2.imread(path)
    if img is None:
        print(f"読み込み失敗: {path}")
        return None
    dets, ms = det.infer(img)
    v = verdict_of(dets)
    os.makedirs(RESULT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_{os.path.basename(path)}"
    out_path = os.path.join(RESULT_DIR, name)
    cv2.imwrite(out_path, draw(img, dets, v, ms))
    log_result(path, v, dets, ms, image=name)
    print(f"{os.path.basename(path)}: 判定={v} / {detail_of(dets)} / {ms:.1f} ms -> {out_path}")
    return v


# ---------------- デバイスモード (タッチUI) ----------------
state = {
    "jpg": None, "raw": None, "verdict": "-", "detail": "", "ms": 0.0,
    "camera": False, "lock": threading.Lock(),
}
detector = None  # deviceモードで main が設定


def open_camera(preferred=-1):
    """カラー映像が取れるカメラを探して開く。
    Gemini 215 のような複合デバイスは /dev/video* が複数あり、色映像は
    途中番号 (実測では video4) に出るため、実フレームの形で判定する。
    preferred >= 0 のときはその番号だけを試す。"""
    cands = [preferred] if preferred >= 0 else [4, 0, 1, 2, 3, 5, 6, 7]
    for idx in cands:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 表示遅延対策: 古いフレームを溜めない
        for _ in range(20):
            ok, fr = cap.read()
            if ok and fr is not None and len(fr.shape) == 3:
                print(f"カメラ: /dev/video{idx} を使用 ({fr.shape[1]}x{fr.shape[0]})")
                return cap, idx
            time.sleep(0.1)
        cap.release()
    return None, -1


def _push_frame(frame):
    dets, ms = detector.infer(frame)
    v = verdict_of(dets)
    annotated = draw(frame, dets, v, ms)
    _, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    with state["lock"]:
        state["jpg"] = jpg.tobytes()
        state["raw"] = frame
        state["verdict"] = v
        state["detail"] = detail_of(dets)
        state["ms"] = ms


def source_loop(source):
    """カメラ or 静止画ソースを読み続けて state を更新する"""
    if isinstance(source, str):
        static_img = cv2.imread(source)
        if static_img is None:
            print(f"静止画ソースが読めない: {source}")
            return
        with state["lock"]:
            state["camera"] = True
        print("デバイスモード: 映像ソース開始 (静止画)")
        while True:
            _push_frame(static_img)
            time.sleep(0.5)

    # カメラ: 自動検出。切断・抜き差し時は再検出して復帰する
    print("デバイスモード: 映像ソース開始 (カメラ)")
    while True:
        cap, idx = open_camera(source)
        if cap is None:
            with state["lock"]:
                state["camera"] = False
            time.sleep(3)
            continue
        with state["lock"]:
            state["camera"] = True
        # 取り込み専用スレッドが常に最新フレームだけを保持する。
        # 推論 (~30ms) より取り込み (30fps) が速いため、推論ループから直接
        # read() するとドライバのバッファに古いフレームが溜まり表示が遅れる。
        grab = {"frame": None, "seq": 0, "fails": 0, "stop": False}

        def grabber():
            while not grab["stop"]:
                ok, fr = cap.read()
                if not ok or fr is None:
                    grab["fails"] += 1
                    time.sleep(0.05)
                    continue
                grab["fails"] = 0
                grab["frame"] = fr
                grab["seq"] += 1

        gt = threading.Thread(target=grabber, daemon=True)
        gt.start()
        last_seq = 0
        try:
            while True:
                if grab["fails"] > 50:
                    print(f"カメラ video{idx}: フレーム取得失敗が続くため再接続する")
                    break
                if grab["seq"] == last_seq:
                    time.sleep(0.005)
                    continue
                last_seq = grab["seq"]
                _push_frame(grab["frame"])
        except Exception as e:
            print(f"映像ループ例外: {e}")
        finally:
            grab["stop"] = True
            gt.join(timeout=2)
            cap.release()
            with state["lock"]:
                state["camera"] = False


def serve_ui(port=8080):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    with open(UI_PATH, "rb") as f:
        ui_html = f.read()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(ui_html)))
                self.end_headers()
                self.wfile.write(ui_html)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with state["lock"]:
                            jpg = state["jpg"]
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.033)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path.startswith("/frame"):
                # 最新の注釈付きフレームを1枚返す。UI はこれをポーリング表示する
                # (MJPEG の常時接続は切断後にブラウザが復帰しないため)。
                with state["lock"]:
                    jpg = state["jpg"]
                if jpg:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                else:
                    self.send_response(503)
                    self.end_headers()
            elif self.path == "/api/status":
                with state["lock"]:
                    s = {"verdict": state["verdict"], "detail": state["detail"],
                         "ms": state["ms"], "camera": state["camera"]}
                s["counts"] = read_counts()
                self._json(s)
            elif self.path == "/api/history":
                self._json(read_history())
            elif self.path.startswith("/results/"):
                name = os.path.basename(self.path.split("?")[0][len("/results/"):])
                p = os.path.join(RESULT_DIR, name)
                if os.path.isfile(p):
                    with open(p, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/api/capture":
                with state["lock"]:
                    frame = None if state["raw"] is None else state["raw"].copy()
                if frame is None:
                    self._json({"error": "カメラ映像がありません"}, 400)
                    return
                v, detail, name, ms = judge_and_save(detector, frame, "capture")
                self._json({"verdict": v, "detail": detail, "saved": name, "ms": ms})
            elif self.path == "/api/upload":
                import cgi
                form = cgi.FieldStorage(fp=self.rfile, headers=self.headers,
                                        environ={"REQUEST_METHOD": "POST"})
                item = form["file"] if "file" in form else None
                if item is None or not getattr(item, "file", None):
                    self._json({"error": "ファイルがありません"}, 400)
                    return
                data = item.file.read()
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    self._json({"error": "画像として読めませんでした"}, 400)
                    return
                v, detail, name, ms = judge_and_save(detector, img, "upload")
                self._json({"verdict": v, "detail": detail, "saved": name, "ms": ms})
            else:
                self.send_response(404)
                self.end_headers()

    print(f"UI: http://0.0.0.0:{port}/")
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()


def main():
    global detector
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["image", "images", "device"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--cam", type=int, default=-1,
                    help="カメラ番号。-1 (既定) はカラー映像が取れるノードを自動検出")
    ap.add_argument("--source", help="静止画ファイルを指定するとカメラの代わりに使う")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    detector = TRTDetector()
    if args.mode == "image":
        run_image(detector, args.path)
    elif args.mode == "images":
        files = sorted(f for f in os.listdir(args.path)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        if not files:
            print("画像が見つからない")
            return
        for f in files:
            run_image(detector, os.path.join(args.path, f))
    elif args.mode == "device":
        src = args.source if args.source else args.cam
        threading.Thread(target=source_loop, args=(src,), daemon=True).start()
        serve_ui(args.port)


if __name__ == "__main__":
    main()
