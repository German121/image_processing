"""Сбор кадров из видеопотока для разметки.

Каждые INTERVAL секунд сохраняет кадр в папку OUT_DIR. Запуск: python 05_collect_frames.py
Параметры можно задать и в командной строке, например:
    python 05_collect_frames.py --source "http://.../index.m3u8?token=..." --interval 20 --minutes 60 --no-show
"""
import argparse
import os
import time
from datetime import datetime

import cv2

from vs_utils import fit_width, imwrite, is_stream, open_source, parse_source, read_frame

# ═══════════════════════════════════════════════════════════════════════
# НАСТРОЙКИ
# ═══════════════════════════════════════════════════════════════════════

SOURCE = 0             # 0 = веб-камера, путь к видеофайлу или адрес трансляции (.m3u8, rtsp://)
OUT_DIR = "frames"     # Папка для кадров
INTERVAL = 10          # Секунд между сохраняемыми кадрами
MINUTES = 30           # Сколько минут собирать (0 = до нажатия q)
PREFIX = "cam"         # Начало имени файла кадра

parser = argparse.ArgumentParser(description="Сбор кадров из видеопотока")
parser.add_argument("--source", default=SOURCE)
parser.add_argument("--out", default=OUT_DIR)
parser.add_argument("--interval", type=float, default=INTERVAL)
parser.add_argument("--minutes", type=float, default=MINUTES)
parser.add_argument("--prefix", default=PREFIX)
parser.add_argument("--no-show", action="store_true", help="не показывать окно (для работы в фоне)")
args = parser.parse_args()
source = parse_source(args.source)

# ═══════════════════════════════════════════════════════════════════════
# ГЛАВНЫЙ ЦИКЛ
# ═══════════════════════════════════════════════════════════════════════

os.makedirs(args.out, exist_ok=True)
cap = open_source(source)
start = time.time()
last_saved = -args.interval
saved = 0
frame_index = 0
fps = cap.get(cv2.CAP_PROP_FPS)
live = isinstance(source, int) or is_stream(source) or fps <= 0
print(f"Сбор кадров каждые {args.interval} с в папку {args.out}. [q] — выход", flush=True)

while True:
    cap, frame = read_frame(cap, source)
    if frame is None:
        break   # конец видеофайла

    elapsed = time.time() - start if live else frame_index / fps
    frame_index += 1
    if elapsed - last_saved >= args.interval - 1e-7:
        path = os.path.join(args.out, f"{args.prefix}_{datetime.now():%Y%m%d_%H%M%S}_{saved:05d}.jpg")
        imwrite(path, frame)
        last_saved = elapsed
        saved += 1
        print(f"{saved:5d}  {path}", flush=True)

    if not args.no_show:
        cv2.imshow("Collect frames", fit_width(frame))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    if args.minutes and elapsed >= args.minutes * 60:
        break

cap.release()
if not args.no_show:
    cv2.destroyAllWindows()
print(f"Сохранено кадров: {saved}", flush=True)
