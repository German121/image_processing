"""Поиск лица только в записанных фрагментах учебного наблюдения."""

from pathlib import Path
import math

import cv2
import numpy as np

from vs_utils import imwrite


UNKNOWN = "Неизвестный"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Пустой эмбеддинг лица")
    return vector / norm


def open_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def box_of(face, frame):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (round(v) for v in face.bbox)
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def crop_face(frame, face):
    x1, y1, x2, y2 = box_of(face, frame)
    return frame[y1:y2, x1:x2]


def sharpness(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (96, 96))
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def person_photos(app, folder, min_width):
    if not folder.is_dir():
        raise FileNotFoundError(f"Папка не найдена: {folder}")
    for person in sorted(folder.iterdir()):
        if not person.is_dir():
            continue
        embeddings = []
        for path in sorted(person.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
                continue
            image = open_image(path)
            if image is None:
                continue
            faces = app.get(image)
            if len(faces) != 1:
                continue
            face = faces[0]
            crop = crop_face(image, face)
            if (crop.size and min(crop.shape[:2]) >= min_width and face.det_score >= 0.65
                    and sharpness(crop) >= 40 and face.embedding is not None):
                embeddings.append(unit(face.embedding))
        yield person.name, embeddings


def build_gallery(app, folder, min_width):
    gallery = {}
    for name, vectors in person_photos(app, folder, min_width):
        if len(vectors) < 2:
            raise ValueError(f"Для «{name}» нужны хотя бы два чётких фото с одним лицом.")
        gallery[name] = unit(np.mean(vectors, axis=0))
    if not gallery:
        raise ValueError("В базе лиц нет участников")
    return gallery


def similarities(gallery, checks, *, require_other=True):
    genuine, others = [], []
    for person, samples in checks:
        for vector in samples:
            scores = {name: float(vector @ reference) for name, reference in gallery.items()}
            if person in scores:
                genuine.append(scores.pop(person))
            if scores:
                others.append(max(scores.values()))
    if not genuine or (require_other and not others):
        raise ValueError("Для порога нужны независимые фото своих и чужих лиц.")
    return np.array(genuine), np.array(others)


def calibrate(app, gallery, folder, min_width, output, fixed=None):
    from matplotlib import pyplot as plt

    genuine, others = similarities(gallery, person_photos(app, folder, min_width), require_other=fixed is None)
    boundaries = np.unique(np.r_[-1.0001, genuine, others, 1.0001])
    thresholds = (boundaries[:-1] + boundaries[1:]) / 2
    if fixed is None:
        if others.max() < genuine.min():
            threshold = float((others.max() + genuine.min()) / 2)
        else:
            def loss(value):
                false_matches = (others >= value).mean()
                missed_matches = (genuine < value).mean()
                return false_matches + missed_matches, false_matches, abs(value - 0.5)

            threshold = float(min(thresholds, key=loss))
    else:
        threshold = fixed

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-1, 1, 41)
    if others.size:
        ax.hist(others, bins=bins, alpha=0.6, label="Другой участник (лучшее сходство)")
    ax.hist(genuine, bins=bins, alpha=0.6, label="Тот же участник")
    ax.axvline(threshold, color="black", linestyle="--", label=f"Порог {threshold:.3f}")
    ax.set(xlabel="Косинусное сходство", ylabel="Число проверок")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return threshold, {"same_count": len(genuine), "other_count": len(others),
                       "same_range": [float(genuine.min()), float(genuine.max())],
                       "other_range": [float(others.min()), float(others.max())] if others.size else None,
                       "false_match_rate": float((others >= threshold).mean()) if others.size else None,
                       "miss_rate": float((genuine < threshold).mean())}


def nearest_face(faces, frame, box, kind, min_width):
    x1, y1, x2, y2 = box
    x = (x1 + x2) / 2
    y = y1 + (y2 - y1) * (0.25 if kind == "sleeping" else 0.5)
    candidates = []
    for face in faces:
        a, b, c, d = box_of(face, frame)
        width = c - a
        if width < min_width or d - b < min_width or face.det_score < 0.65 or face.embedding is None:
            continue
        separation = math.hypot((a + c) / 2 - x, (b + d) / 2 - y)
        crop = crop_face(frame, face)
        if separation <= 3 * width and sharpness(crop) >= 40:
            candidates.append((separation, -width, face, crop))
    if not candidates:
        return None
    _, _, face, crop = min(candidates, key=lambda item: item[:2])
    return face, crop


def identify_event(app, gallery, event, out, threshold, min_width):
    cap = cv2.VideoCapture(str(out / event["clip"]))
    if not cap.isOpened():
        raise OSError(f"Не удалось открыть {event['clip']}")
    best = None
    try:
        for observation in event["boxes"]:
            if not event["start_s"] <= observation["time_s"] <= event["end_s"]:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, observation["frame"])
            ok, frame = cap.read()
            if not ok:
                continue
            nearest = nearest_face(app.get(frame), frame, observation["box"], event["type"], min_width)
            if nearest is None:
                continue
            face, crop = nearest
            priority = (crop.shape[0] * crop.shape[1], face.det_score)
            if best is None or priority > best[0]:
                best = (priority, unit(face.embedding), crop.copy())
    finally:
        cap.release()
    event.update(person=UNKNOWN, similarity=None, face=None)
    if best is None:
        return
    _, vector, crop = best
    score, name = max((float(np.clip(vector @ reference, -1, 1)), name) for name, reference in gallery.items())
    path = Path("faces") / f"{event['id']:03d}.jpg"
    imwrite(str(out / path), crop)
    event.update(person=name if score >= threshold else UNKNOWN, similarity=round(score, 4), face=path.as_posix())


def add_faces(args, session, events):
    if args.face_model_dir is None:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                           allowed_modules=["detection", "recognition"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        model_name = "InsightFace buffalo_l"
    else:
        from opencv_face import OpenCVFaceAnalysis

        app = OpenCVFaceAnalysis(args.face_model_dir)
        model_name = "YuNet / SFace"
    min_width = args.face_min_width
    gallery = build_gallery(app, args.gallery, min_width=max(60, min_width))
    threshold = args.face_threshold
    if args.face_check is not None:
        threshold, calibration = calibrate(app, gallery, args.face_check, min_width,
                                           args.out / "similarity.png", fixed=threshold)
        session["face_calibration"] = calibration
    (args.out / "faces").mkdir(exist_ok=True)
    for event in events:
        identify_event(app, gallery, event, args.out, threshold, min_width)
    session.update(face_checked=True, face_model=model_name, face_threshold=round(threshold, 4), face_min_width=min_width,
                   registered_people=sorted(gallery))
