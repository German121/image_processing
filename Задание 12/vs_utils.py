"""Общие функции для скриптов набора: открытие источника и сохранение изображений."""
import os
import time
from datetime import datetime

import cv2


DIRECT = (".m3u8", ".mp4", ".avi", ".mkv", ".mov", ".ts")
_live = {}          # источник → True, если это прямая трансляция (её при обрыве нужно переподключать)


def parse_source(value):
    """'0' → 0 (индекс камеры); иначе строка: путь к файлу, адрес трансляции или ссылка на страницу с видео."""
    return int(value) if str(value).isdigit() else value


def resolve(source):
    """Адрес, который понимает OpenCV, и признак прямой трансляции.

    Камера и файл открываются как есть. Прямой адрес потока (rtsp://, ...index.m3u8) — тоже.
    Ссылку на страницу с видео (Rutube, VK Видео и сотни других сайтов) превращает
    в адрес видеопотока библиотека yt-dlp: так открываются и записи, и прямые трансляции."""
    if not isinstance(source, str) or "://" not in source:
        return source, False
    path = source.split("?")[0].lower()
    if source.startswith(("rtsp://", "rtmp://")) or path.endswith(DIRECT):
        return source, source.startswith(("rtsp://", "rtmp://")) or path.endswith((".m3u8", ".ts"))
    import yt_dlp
    options = {"quiet": True, "no_warnings": True,
               "format": "bestvideo[height<=1080][vcodec^=avc1][protocol^=m3u8]/bestvideo[height<=1080][protocol^=m3u8]/best[protocol^=m3u8]/bestvideo[height<=1080][vcodec^=avc1]/bestvideo[height<=1080]/best[height<=1080]/best"}
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(source, download=False)
    except Exception as error:
        raise SystemExit(f"Не удалось получить видео по ссылке {source}: {error}")
    return info["url"], bool(info.get("is_live"))


def is_stream(source):
    """Источник — прямая трансляция (а не камера, файл или запись на сайте)."""
    return _live.get(source, False)


def open_source(source, retry=10):
    """Открывает источник. Трансляцию пытается открыть, пока она не ответит; остальное — один раз.
    Для сетевых адресов задан таймаут 15 с: без него при обрыве трансляции чтение кадра ждёт бесконечно."""
    while True:
        url, _live[source] = resolve(source)
        if isinstance(url, str) and "://" in url:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000,
                                                         cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000])
        else:
            cap = cv2.VideoCapture(url)
        if cap.isOpened():
            return cap
        if not is_stream(source):
            raise SystemExit(f"Не удалось открыть источник: {source}")
        print(f"{datetime.now():%H:%M:%S} трансляция не открылась, повтор через {retry} с", flush=True)
        time.sleep(retry)


def read_frame(cap, source, retry=10):
    """Читает кадр; при обрыве трансляции переподключается. Возвращает (cap, frame) или (cap, None) в конце записи."""
    ret, frame = cap.read()
    while not ret and is_stream(source):
        print(f"{datetime.now():%H:%M:%S} поток прервался, переподключение", flush=True)
        cap.release()
        time.sleep(retry)
        cap = open_source(source)
        ret, frame = cap.read()
    return cap, (frame if ret else None)


def imwrite(path, image, quality=92):
    """Сохраняет изображение. cv2.imwrite в Windows не сохраняет файлы, если в пути есть кириллица,
    поэтому кодируем изображение в памяти и записываем байты средствами Python."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, data = cv2.imencode(ext, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"Не удалось закодировать изображение для {path}")
    with open(path, "wb") as f:
        f.write(data.tobytes())


def fit_width(frame, width=960):
    """Уменьшает кадр для показа в окне, сохраняя пропорции."""
    h, w = frame.shape[:2]
    return frame if w <= width else cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
