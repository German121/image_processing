"""Локальный мониторинг учебной съёмки и запись фрагментов событий."""

import argparse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import cv2

from train_model import CLASSES, iou
from vs_utils import fit_width, imwrite, is_stream, open_source, parse_source, read_frame


# Минимальная длительность и допустимый пропуск в секундах.
RULES = {"phone_usage": (2.0, 1.0), "sleeping": (4.0, 1.5),
         "drink": (2.0, 1.0), "food": (2.0, 1.0)}
COLORS = {"phone_usage": (36, 215, 250), "sleeping": (203, 128, 235),
          "drink": (255, 168, 78), "food": (76, 206, 136)}
PRE = 2.0
POST = 2.0
INTERVAL = 0.25


@dataclass
class Detection:
    kind: str
    box: tuple
    confidence: float


@dataclass
class Track:
    kind: str
    start: float
    last: float
    box: tuple
    hits: list = field(default_factory=list)
    missing_since: float | None = None
    clip: object = None

    def just_seen(self, index, t, det):
        self.last, self.box, self.missing_since = t, det.box, None
        self.hits.append((index, t, det.box, det.confidence))


def distance(a, b):
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)


def mark(frame, detections, t):
    image = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det.box
        color = COLORS[det.kind]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{det.kind} {det.confidence:.2f}"
        cv2.putText(image, label, (x1, max(y1 - 5, 16)), 0, 0.52, (29, 28, 30), 3, cv2.LINE_AA)
        cv2.putText(image, label, (x1, max(y1 - 5, 16)), 0, 0.52, color, 1, cv2.LINE_AA)
    cv2.putText(image, f"{t:07.2f} s", (8, 20), 0, 0.55, (25, 25, 25), 3, cv2.LINE_AA)
    cv2.putText(image, f"{t:07.2f} s", (8, 20), 0, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
    return image


class Clip:
    def __init__(self, track, number, out, fps, size, buffer, frame, det, t):
        self.path = Path("clips") / f"{number:03d}.mp4"
        self.picture = Path("frames") / f"{number:03d}.jpg"
        self.writer = cv2.VideoWriter(str(out / self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.writer.isOpened():
            raise OSError(f"Не открылась запись видео {self.path}")
        earlier = [item for item in buffer if item[1] + 1e-7 >= track.start - PRE]
        self.first_index, self.first_time, _ = earlier[0]
        self.last_time = t
        self.end = None
        self.truncated = False
        self.track = track
        self.number = number
        try:
            for _, _, encoded in earlier[:-1]:
                self.writer.write(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
            self.writer.write(frame)
            imwrite(str(out / self.picture), mark(frame, [det], t))
        except BaseException:
            self.writer.release()
            raise

    def append(self, frame, t):
        self.writer.write(frame)
        self.last_time = t

    def finish(self):
        self.writer.release()
        return {
            "id": self.number, "type": self.track.kind, "start_s": round(self.track.start, 3),
            "end_s": round(self.end, 3), "duration_s": round(self.end - self.track.start, 3),
            "clip_start_s": round(self.first_time, 3), "clip_last_frame_s": round(self.last_time, 3),
            "truncated_at_end": self.truncated,
            "clip": self.path.as_posix(), "frame": self.picture.as_posix(),
            "boxes": [{"frame": i - self.first_index, "time_s": round(t, 3), "box": list(box),
                       "confidence": round(conf, 4)} for i, t, box, conf in self.track.hits
                      if i >= self.first_index and t <= self.end],
        }


class EventRecorder:
    def __init__(self, out, fps, size, interval):
        self.out, self.fps, self.size, self.interval = out, fps, size, interval
        self.buffer = deque()
        self.tracks = []
        self.clips = []
        self.events = []
        self.sequence = 0
        self.buffer_seconds = PRE + max(rule[0] for rule in RULES.values()) + 2 * interval

    def add_frame(self, index, t, frame):
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 89])
        if not ok:
            raise OSError("Не удалось записать кадр в буфер")
        self.buffer.append((index, t, encoded))
        while self.buffer[0][1] < t - self.buffer_seconds:
            self.buffer.popleft()
        for clip in self.clips[:]:
            if clip.end is not None and t > clip.end + POST + 1e-7:
                self.events.append(clip.finish())
                self.clips.remove(clip)
            else:
                clip.append(frame, t)

    def add_detections(self, index, t, frame, detections):
        # Сопоставляем рамки одного класса, чтобы не склеивать соседние события.
        candidates = []
        for i, track in enumerate(self.tracks):
            limit = RULES[track.kind][1] if track.clip else 2.2 * self.interval
            if t - track.last >= limit - 1e-7:
                continue
            for j, det in enumerate(detections):
                if det.kind != track.kind:
                    continue
                overlap = iou(track.box, det.box)
                dist = distance(track.box, det.box)
                scale = max(track.box[2] - track.box[0], track.box[3] - track.box[1],
                            det.box[2] - det.box[0], det.box[3] - det.box[1])
                if overlap >= 0.12 or dist <= max(12, scale * 0.8):
                    candidates.append((-overlap, dist, i, j))

        matched_tracks, matched_boxes = set(), set()
        for _, _, i, j in sorted(candidates):
            if i in matched_tracks or j in matched_boxes:
                continue
            matched_tracks.add(i)
            matched_boxes.add(j)
            track = self.tracks[i]
            track.just_seen(index, t, detections[j])
            if track.clip is None and t - track.start >= RULES[track.kind][0] - 1e-7:
                self.sequence += 1
                track.clip = Clip(track, self.sequence, self.out, self.fps, self.size, self.buffer,
                                  frame, detections[j], t)
                self.clips.append(track.clip)

        kept = []
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                if track.missing_since is None:
                    track.missing_since = t
                limit = RULES[track.kind][1] if track.clip else 2.2 * self.interval
                if t - track.last >= limit - 1e-7:
                    if track.clip:
                        track.clip.end = track.missing_since
                    continue
            kept.append(track)

        for j, det in enumerate(detections):
            if j not in matched_boxes:
                track = Track(det.kind, t, t, det.box)
                track.just_seen(index, t, det)
                kept.append(track)
        self.tracks = kept

    def finish(self, duration):
        for clip in self.clips:
            if clip.end is None:
                clip.end = clip.track.missing_since
                if clip.end is None:
                    clip.end = min(duration, clip.track.last + self.interval)
            clip.truncated = duration + 1e-7 < clip.end + POST
            self.events.append(clip.finish())
        self.clips.clear()
        return sorted(self.events, key=lambda event: (event["start_s"], event["id"]))


def record_pending(recorder, model, args, pending, detections):
    sampled_frames = [frame for _, _, frame, sample in pending if sample]
    results = iter(model.predict(sampled_frames, conf=args.conf, imgsz=args.imgsz, device=args.device,
                                 batch=len(sampled_frames), verbose=False)) if sampled_frames else iter(())
    for index, time, frame, sample in pending:
        recorder.add_frame(index, time, frame)
        if sample:
            detections = [Detection(model.names[int(kind)], tuple(round(v) for v in box), score)
                          for *box, score, kind in next(results).boxes.data.cpu().tolist()
                          if model.names[int(kind)] in RULES]
            recorder.add_detections(index, time, frame, detections)
    return detections


def observe(args, model):
    out = args.out
    source = parse_source(args.source)
    cap = open_source(source)
    recorder = None
    duration = 0.0
    started = datetime.now().astimezone()
    setup_time = monotonic()
    index, samples, next_sample = 0, 0, 0.0
    detections = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or not 1 <= fps <= 120:
        fps = 25.0
    live = isinstance(source, int) or is_stream(source)
    batch_size = 1 if live or args.show else 8
    pending = []
    pending_samples = 0
    try:
        while True:
            cap, frame = read_frame(cap, source)
            if frame is None:
                break
            if recorder is None:
                height, width = frame.shape[:2]
                recorder = EventRecorder(out, fps, (width, height), args.interval)
                started = datetime.now().astimezone()
                setup_time = monotonic()
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            # Для файла время берём из позиции кадра. Скорость открытия файла на него не влияет.
            t = monotonic() - setup_time if live else index / fps
            if args.seconds and t >= args.seconds:
                break
            duration = t + 1 / fps
            sample = t + 1e-7 >= next_sample
            pending.append((index, t, frame, sample))
            if sample:
                next_sample = (math.floor((t + 1e-7) / args.interval) + 1) * args.interval
                samples += 1
                pending_samples += 1
            if pending_samples >= batch_size or batch_size == 1:
                ready, pending = pending, []
                detections = record_pending(recorder, model, args, ready, detections)
                pending_samples = 0
            index += 1
            if args.show:
                cv2.imshow("Classroom monitoring", fit_width(mark(frame, detections, t)))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        if pending:
            record_pending(recorder, model, args, pending, detections)
    except KeyboardInterrupt:
        print("Наблюдение остановлено. Сохраняю журнал.")
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
        events = recorder.finish(duration) if recorder is not None else []

    if recorder is None:
        raise OSError("Источник открылся, но в нём нет кадров")
    source_name = f"Камера {source}" if isinstance(source, int) else Path(source).name
    if isinstance(source, str) and "://" in source:
        source_name = urlsplit(source).hostname or "Сетевой источник"
    session = {
        "mode": "demo" if args.demo else "single_video" if args.single_video else "observation",
        "source": source_name, "live": live,
        "started": started.isoformat(timespec="seconds"),
        "ended": datetime.now().astimezone().isoformat(timespec="seconds"),
        "duration_s": round(duration, 3), "width": width, "height": height, "fps": round(fps, 3),
        "frames": index,
        "detection_samples": samples, "processing_seconds": round(monotonic() - setup_time, 3),
        "model": Path(args.model).name, "conf": args.conf, "interval_s": args.interval,
        "pre_s": PRE, "post_s": POST, "rules": RULES,
        "face_checked": False, "face_threshold": None,
    }
    return session, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="0, путь к видео, IP-камера или ссылка")
    parser.add_argument("--model", required=True, help="Веса YOLO26 для четырёх классов")
    parser.add_argument("--out", type=Path, default=Path("observation"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--interval", type=float, default=INTERVAL)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float, help="Остановить наблюдение через указанное время")
    parser.add_argument("--show", action="store_true", help="Показывать рамки в окне OpenCV")
    parser.add_argument("--gallery", type=Path, help="Папка с локальной базой лиц")
    parser.add_argument("--face-check", type=Path, help="Независимые кадры для гистограммы сходства")
    parser.add_argument("--face-model-dir", type=Path, help="Папка с весами YuNet и SFace для OpenCV")
    parser.add_argument("--face-threshold", type=float)
    parser.add_argument("--face-min-width", type=int, default=40)
    parser.add_argument("--scenario", type=Path, help="Таблица сценария (CSV)")
    parser.add_argument("--demo", action="store_true", help="Пометить отчёт как демонстрационный")
    parser.add_argument("--single-video", action="store_true", help="Указать, что сценарий восстановлен по записи")
    args = parser.parse_args()
    if (not 0 < args.interval <= 0.5 or not 0 < args.conf < 1 or args.face_min_width < 1
            or args.seconds is not None and args.seconds <= 0):
        parser.error("Проверьте пороги, интервал и длительность")
    if (args.face_check is not None or args.face_model_dir is not None) and args.gallery is None:
        parser.error("Укажите папку с базой лиц (--gallery)")
    if args.face_threshold is not None and (args.gallery is None or not -1 <= args.face_threshold <= 1):
        parser.error("Для порога сходства в диапазоне [-1, 1] нужна база лиц")
    if args.gallery is not None and args.face_check is None and args.face_threshold is None:
        parser.error("Для базы лиц укажите проверочные кадры (--face-check) или измеренный --face-threshold")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"Выберите пустую папку результатов: {args.out}")

    import torch
    from ultralytics import YOLO
    from faces import add_faces
    from report import compare_scenario, save_report

    torch.set_num_threads(args.threads)
    model = YOLO(args.model)
    if set(model.names.values()) != set(CLASSES):
        parser.error("Укажите собственную модель с классами phone_usage, sleeping, drink и food")
    for name in ("clips", "frames"):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    session, events = observe(args, model)
    (args.out / "journal.json").write_text(json.dumps({"session": session, "events": events}, ensure_ascii=False,
                                                      indent=2), encoding="utf-8")
    if args.gallery is not None:
        add_faces(args, session, events)
    (args.out / "journal.json").write_text(json.dumps({"session": session, "events": events}, ensure_ascii=False,
                                                      indent=2), encoding="utf-8")
    summary = compare_scenario(args.scenario, session, events, args.out) if args.scenario else None
    if summary is not None:
        (args.out / "scenario_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    save_report(args.out, session, events, summary)
    print(f"Событий: {len(events)}. Отчёт: {args.out / '12.docx'}")


if __name__ == "__main__":
    main()
