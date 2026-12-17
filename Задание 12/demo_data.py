"""Рисованные данные для проверки программы без съёмки людей."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


CLASSES = ("phone_usage", "sleeping", "drink", "food")
WIDTH, HEIGHT = 640, 360
PALETTES = (
    ((192, 205, 209), (142, 154, 160), (112, 145, 176)),
    ((199, 208, 199), (169, 164, 145), (151, 143, 116)),
    ((190, 197, 218), (148, 153, 170), (114, 146, 185)),
    ((215, 205, 190), (171, 161, 156), (141, 154, 172)),
)
SEATS = ((156, 174, 0.72), (460, 179, 0.78), (166, 295, 1.18), (452, 303, 1.25))
CLOTHES = ((140, 105, 65), (81, 112, 98), (126, 87, 143), (94, 132, 168))
SKIN = ((160, 195, 232), (131, 161, 199), (116, 155, 204), (170, 207, 238))


def room(palette, shift):
    wall, floor, _ = PALETTES[palette]
    image = np.full((HEIGHT, WIDTH, 3), wall, dtype=np.uint8)
    image[108:] = floor
    cv2.rectangle(image, (179 + shift, 15), (456 + shift, 91), (90, 103, 103), -1)
    cv2.rectangle(image, (187 + shift, 21), (448 + shift, 85), (118, 134, 125), -1)
    for y, length in ((40, 120), (54, 158), (68, 102)):
        cv2.line(image, (230 + shift, y), (230 + shift + length, y), (151, 166, 155), 1)
    cv2.rectangle(image, (26, 14), (112, 91), (227, 217, 190), -1)
    cv2.line(image, (68, 14), (68, 91), wall, 3)
    cv2.line(image, (26, 49), (112, 49), wall, 3)
    cv2.rectangle(image, (554, 33), (610, 109), (137, 149, 161), -1)
    return image


def person(image, seat, pose, stage, rng, shift, jitter):
    x, y, scale = SEATS[seat]
    x += shift + jitter
    scale *= float(rng.uniform(0.92, 1.09))
    facing = -1 if seat % 2 else 1
    skin = SKIN[(seat + stage) % len(SKIN)]
    shirt = CLOTHES[(seat - stage) % len(CLOTHES)]
    desk = PALETTES[stage][2]
    ink = (53, 49, 45)

    def point(dx, dy):
        return round(x + scale * dx), round(y + scale * dy)

    def rectangle(a, b, color, thickness=-1):
        cv2.rectangle(image, point(*a), point(*b), color, thickness, cv2.LINE_AA)

    def ellipse(dx, dy, axes, color, tilt=0):
        size = tuple(max(1, round(scale * r)) for r in axes)
        cv2.ellipse(image, point(dx, dy), size, tilt, 0, 360, color, -1, cv2.LINE_AA)

    def line(a, b, color, width):
        cv2.line(image, point(*a), point(*b), color, max(1, round(scale * width)), cv2.LINE_AA)

    rectangle((-34, -41), (34, 10), (121, 122, 117), 2)
    ellipse(0, -24, (38, 30), shirt, 28 * facing if pose == "sleeping" else 0)
    hx = 26 * facing if pose == "sleeping" else int(rng.integers(-7, 8))
    hy = -16 if pose == "sleeping" else -61
    ellipse(hx, hy - 3, (28, 30), ink, 55 * facing if pose == "sleeping" else 0)
    ellipse(hx, hy + 2, (25, 27), skin, 55 * facing if pose == "sleeping" else 0)
    if pose != "sleeping":
        ellipse(hx - 9, hy, (2, 3), ink)
        ellipse(hx + 9, hy, (2, 3), ink)
        line((hx - 6, hy + 12), (hx + 6, hy + 12), ink, 1)
    else:
        line((hx - 7, hy + 4), (hx + 7, hy + 4), ink, 2)

    rectangle((-83, 2), (83, 17), (80, 104, 129))
    rectangle((-85, -3), (85, 6), desk)
    rectangle((-69, 18), (-63, 35), (94, 101, 104))
    rectangle((63, 18), (69, 35), (94, 101, 104))
    rectangle((-54, -9), (-19, 1), (223, 227, 229))
    line((-49, -5), (-24, -5), (161, 166, 170), 1)

    if pose == "sleeping":
        line((-27, -18), (14 * facing, -7), shirt, 13)
        left = min(-40, hx - 29)
        right = max(40, hx + 29)
        return (point(left, -55) + point(right, 2)), round(scale * 50)

    line((-27, -24), (-18, -5), shirt, 12)
    line((25, -25), (39, -9), shirt, 12)
    ellipse(43, -7, (7, 5), skin)
    px = int(rng.integers(22, 46)) * facing
    if pose == "phone_usage":
        py = int(rng.integers(-51, -29))
        line((23 * facing, -23), (px, py + 14), skin, 7)
        rectangle((px - 11, py - 17), (px + 11, py + 17), (51, 46, 41))
        rectangle((px - 8, py - 13), (px + 8, py + 11), (175, 143, 101))
        ellipse(px, py + 14, (2, 2), (211, 217, 214))
        box = point(px - 11, py - 17) + point(px + 11, py + 17)
    elif pose == "drink":
        if rng.random() < 0.72:
            rectangle((px - 10, -36), (px + 10, -4), (118, 155, 184))
            rectangle((px - 5, -45), (px + 5, -34), (118, 155, 184))
            rectangle((px - 5, -47), (px + 5, -41), (89, 100, 142))
            rectangle((px - 10, -24), (px + 10, -14), (210, 220, 217))
            box = point(px - 10, -47) + point(px + 10, -4)
        else:
            poly = np.array([point(px - 15, -32), point(px + 15, -32),
                             point(px + 10, -4), point(px - 10, -4)])
            cv2.fillConvexPoly(image, poly, (196, 207, 218), cv2.LINE_AA)
            ellipse(px, -32, (15, 4), (228, 233, 231))
            box = point(px - 15, -36) + point(px + 15, -4)
    elif pose == "food":
        ellipse(px, -6, (23, 6), (208, 226, 235))
        ellipse(px, -12, (18, 8), (90, 158, 217))
        rectangle((px - 19, -18), (px + 19, -13), (83, 130, 94))
        ellipse(px, -22, (19, 9), (104, 170, 224))
        for dx in (-10, -3, 5, 12):
            ellipse(px + dx, -26, (2, 1), (187, 211, 231))
        box = point(px - 19, -31) + point(px + 19, -4)
    else:
        box = None
    return box, round(scale * 50)


def draw(poses, stage, seed, shift=0, movement=0, noise=False):
    rng = np.random.default_rng(seed)
    frame = room(stage, shift)
    labels = []
    face_widths = []
    for seat in range(4):
        pose = poses.get(seat, "normal")
        jitter = int(rng.integers(-12, 13)) + movement
        box, face_width = person(frame, seat, pose, stage, rng, shift, jitter)
        face_widths.append(face_width)
        if box is not None:
            labels.append((CLASSES.index(pose), box))
    if noise:
        gain = rng.uniform(0.74, 1.17, size=(1, 1, 3))
        frame = np.clip(frame * gain + rng.integers(-4, 5, size=(HEIGHT, WIDTH, 1)), 0, 255).astype(np.uint8)
        if rng.random() < 0.22:
            frame = cv2.GaussianBlur(frame, (3, 3), 0.65)
    return frame, labels, face_widths


def build_dataset(root):
    root = root.resolve()
    splits = {"train": (144, 1400), "val": (32, 2200), "test": (48, 3100)}
    for split, (count, salt) in splits.items():
        images = root / "images" / split
        labels = root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(salt)
        for i in range(count):
            poses = {}
            if i % 8 != 0:
                for seat in rng.choice(4, size=int(rng.integers(1, 4)), replace=False):
                    poses[int(seat)] = CLASSES[int(rng.integers(0, 4))]
            stage = (i % 2) if split == "train" else (2 if split == "val" else 3)
            picture, boxes, _ = draw(poses, stage, salt + i, int(rng.integers(-31, 32)), noise=True)
            stem = f"{split}_{i:03d}"
            cv2.imwrite(str(images / f"{stem}.jpg"), picture)
            rows = []
            for kind, (x1, y1, x2, y2) in boxes:
                rows.append(f"{kind} {(x1 + x2)/(2*WIDTH):.6f} {(y1 + y2)/(2*HEIGHT):.6f} "
                            f"{(x2 - x1)/WIDTH:.6f} {(y2 - y1)/HEIGHT:.6f}")
            (labels / f"{stem}.txt").write_text("\n".join(rows), encoding="utf-8")
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()!r}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names: {list(CLASSES)!r}\n", encoding="utf-8"
    )


def build_video(root):
    root.mkdir(parents=True, exist_ok=True)
    # Две одинаковые позы одновременно проверяют разделение событий по объектам.
    script = [
        (6.0, 13.0, "phone_usage", 2), (8.0, 14.0, "phone_usage", 0),
        (19.0, 30.0, "sleeping", 3), (34.0, 42.0, "drink", 1),
        (48.0, 56.0, "food", 2), (58.0, 68.0, "phone_usage", 3),
        (71.0, 80.0, "sleeping", 0), (76.0, 84.0, "drink", 2),
        (91.0, 99.0, "food", 1), (104.0, 113.0, "sleeping", 2),
    ]
    with (root / "scenario.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["start_s", "end_s", "type", "person"])
        writer.writerows((start, end, kind, f"P{seat + 1}") for start, end, kind, seat in script)

    fps = 8
    writer = cv2.VideoWriter(str(root / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise OSError("Не удалось записать demo.mp4")
    try:
        for i in range(120 * fps):
            t = i / fps
            poses = {seat: kind for start, end, kind, seat in script if start <= t < end}
            if 45 <= t < 45.5:  # Короткое появление должно отсеяться правилом.
                poses[0] = "phone_usage"
            if 61 <= t < 61.5:  # Краткий пропуск внутри длинного эпизода.
                poses.pop(3, None)
            shift = -12 if t < 58 else 12
            frame, _, widths = draw(poses, 3, 6700 + int(t // 2) % 5, shift,
                                    round(2 * np.sin(t * 1.7)))
            cv2.putText(frame, "SIMULATED CLASSROOM", (12, HEIGHT - 10), 0, 0.46,
                        (62, 65, 65), 1, cv2.LINE_AA)
            if i == 0:
                cv2.imwrite(str(root / "camera_demo.jpg"), frame)
                print("Условные лица, дальние и ближние места (пиксели):", widths)
            writer.write(frame)
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo"))
    args = parser.parse_args()
    build_dataset(args.out / "dataset")
    build_video(args.out)
