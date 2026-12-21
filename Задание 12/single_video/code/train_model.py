"""Обучение YOLO26 и сравнение моделей на одной тестовой выборке."""

import argparse
import csv
from pathlib import Path
from shutil import copy2

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, img2label_paths


CLASSES = ("phone_usage", "sleeping", "drink", "food")
COCO = {
    "cell phone": "phone_usage", "bottle": "drink", "cup": "drink",
    **dict.fromkeys(("banana", "apple", "sandwich", "orange", "broccoli", "carrot",
                     "hot dog", "pizza", "donut", "cake"), "food"),
}


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def train(data, initial, out, epochs, imgsz, device, batch):
    config = check_det_dataset(str(data), autodownload=False)
    if set(config["names"].values()) != set(CLASSES):
        raise ValueError(f"В data.yaml нужны классы {', '.join(CLASSES)}")
    model = YOLO(str(initial))
    model.train(data=str(data.resolve()), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                workers=0, project=str(out.resolve()), name="training", patience=8, seed=12,
                optimizer="AdamW", lr0=0.002, close_mosaic=4, plots=False, verbose=False)
    weights = Path(model.trainer.best)
    target = out / "best.pt"
    copy2(weights, target)
    copy2(weights.parent.parent / "results.csv", out / "training.csv")
    return target


def test_images(config):
    roots = config.get("test")
    if not roots:
        raise ValueError("В data.yaml укажите отдельно снятую тестовую часть (test).")
    images = []
    for item in ([roots] if isinstance(roots, str) else roots):
        root = Path(item)
        if root.is_dir():
            images.extend(p for p in root.rglob("*") if p.suffix.lower().lstrip(".") in IMG_FORMATS)
        elif root.suffix == ".txt":
            images.extend(root.parent / line.strip() for line in root.read_text(encoding="utf-8").splitlines()
                          if line.strip())
        else:
            raise ValueError(f"Не удалось открыть список или папку {root}")
    if not images:
        raise ValueError("Тестовая выборка пуста")
    return sorted(set(images))


def truth_boxes(image_path, frame, names):
    label = Path(img2label_paths([str(image_path)])[0])
    if not label.exists():
        return []
    h, w = frame.shape[:2]
    boxes = []
    for row in label.read_text(encoding="utf-8-sig").splitlines():
        if not row.strip():
            continue
        kind, cx, cy, bw, bh = map(float, row.split())
        boxes.append((names[int(kind)], ((cx - bw / 2) * w, (cy - bh / 2) * h,
                                        (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return boxes


def evaluate_model(model, image_paths, names, mapped, conf, imgsz, device):
    totals = {key: dict(tp=0, fp=0, fn=0) for key in CLASSES}
    model_classes = {i: mapped[label] for i, label in model.names.items() if label in mapped}
    for path in image_paths:
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError(f"Не удалось прочитать {path}")
        expected = truth_boxes(path, frame, names)
        result = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False,
                               classes=list(model_classes))[0]
        predictions = result.boxes.data.cpu().tolist()
        unmatched = set(range(len(expected)))
        for *box, _, class_id in sorted(predictions, key=lambda row: -row[4]):
            kind = model_classes[int(class_id)]
            candidates = [(iou(box, expected[i][1]), i) for i in unmatched if expected[i][0] == kind]
            overlap, chosen = max(candidates, default=(0.0, -1))
            if overlap >= 0.5:
                totals[kind]["tp"] += 1
                unmatched.remove(chosen)
            else:
                totals[kind]["fp"] += 1
        for i in unmatched:
            totals[expected[i][0]]["fn"] += 1
    rows = []
    for kind, counts in totals.items():
        tp, fp, fn = counts.values()
        rows.append({"class": kind, "supported": kind in model_classes.values(), **counts,
                     "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                     "recall": round(tp / (tp + fn), 4) if tp + fn else None})
    return rows


def compare(data, weights, base, out, conf, imgsz, device):
    config = check_det_dataset(str(data), autodownload=False)
    paths = test_images(config)
    models = [("trained", weights, {kind: kind for kind in CLASSES})]
    if base is not None:
        models.insert(0, ("coco", base, COCO))
    rows = []
    for name, weight_path, mapped in models:
        model = YOLO(str(weight_path))
        rows.extend({"model": name, **row} for row in
                    evaluate_model(model, paths, config["names"], mapped, conf, imgsz, device))
    with (out / "precision_recall.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Оценка на {len(paths)} кадрах. Таблица: {out / 'precision_recall.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--initial", default="yolo26n.pt")
    parser.add_argument("--base", default="yolo26n.pt", help="Веса COCO для сравнения")
    parser.add_argument("--weights", type=Path, help="Пропустить обучение и оценить готовые веса")
    parser.add_argument("--out", type=Path, default=Path("evaluation"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    weights = args.weights or train(args.data, args.initial, args.out, args.epochs,
                                   args.imgsz, args.device, args.batch)
    compare(args.data, weights, args.base or None, args.out, args.conf, args.imgsz, args.device)
