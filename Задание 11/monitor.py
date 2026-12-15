"""Практическая работа №11. Наблюдение за проходом в торговом центре."""
import argparse
import csv
import random
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

CLIPS = """OneLeaveShop2 OneShopOneWait1 OneStopEnter1 OneStopEnter2
OneStopMoveEnter1 OneStopMoveEnter2 OneStopMoveNoEnter1 OneStopMoveNoEnter2
OneStopNoEnter2 ShopAssistant1 ShopAssistant2 ThreePastShop1 ThreePastShop2
TwoEnterShop1 TwoEnterShop2 TwoEnterShop3 TwoLeaveShop1 WalkByShop1""".split()
BASE = "https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2/"
WEIGHTS = Path("..") / "Задание 10" / "own_best.pt"
STEP = 10
BORDER = 0.55


def write_csv(path, rows, columns=None):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def find_events(counts, limit):
    start = None
    for i, n in enumerate(counts):
        if start is None:
            if i > 0 and n >= limit and counts[i - 1] >= limit:
                start = i - 1
        elif n < limit and counts[i - 1] < limit:
            yield start, i - 1
            start = None
    if start is not None:
        end = len(counts) - int(counts[-1] < limit)
        yield start, end


def in_zone(box, height):
    return int(box[5]) == 0 and box[3] >= BORDER * height


def mark(frame, boxes, key):
    h, w = frame.shape[:2]
    y = round(BORDER * h)
    img = frame.copy()
    cv2.line(img, (0, y), (w - 1, y), (20, 210, 250), 1)
    for x1, y1, x2, y2, score, cls in boxes:
        color = (30, 220, 55) if y2 >= BORDER * h else (245, 185, 40)
        if cls != 0:
            color = (50, 40, 255)
        cv2.rectangle(img, (round(x1), round(y1)), (round(x2), round(y2)), color, 2)
        label = "PAV"[int(cls)] + f" {score:.2f}"
        x, y0 = min(round(x1), w - 54), max(round(y1), 13)
        cv2.rectangle(img, (x, y0 - 13), (x + 52, y0), color, -1)
        cv2.putText(img, label, (x + 2, y0 - 2), 0, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
    img = cv2.copyMakeBorder(img, 0, 22, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(img, key, (6, h + 16), 0, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def save(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise IOError(path)
    path.write_bytes(buf.tobytes())


def scan(path, model, conf):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise OSError(f"Не удалось открыть {path}")
    frames = []
    idx = 0
    while cap.grab():
        if idx % STEP == 0:
            ok, frame = cap.retrieve()
            if not ok:
                raise OSError(f"{path}, кадр {idx}")
            result = model(frame, conf=conf, imgsz=480, device="cpu", verbose=False)[0]
            frames.append((idx, frame, result.boxes.data.tolist()))
        idx += 1
    cap.release()
    if not frames:
        raise ValueError(f"Пустая запись {path}")
    return fps, idx, frames


def observe(args):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    model = YOLO(str(args.model))
    if model.names != {0: "person", 1: "animal", 2: "vehicle"}:
        raise ValueError("Нужны веса own_best.pt из задания 10")
    out = args.out
    for folder in ["events", "check", "errors", "boundary"]:
        (out / folder).mkdir(parents=True, exist_ok=True)
    journal, samples, summary, check = [], [], [], []
    pilot = []
    rng = random.Random(11)
    seen = 0
    for number, stem in enumerate(CLIPS, 1):
        name = stem + "cor.mpg"
        path = args.source / name
        url = BASE + stem + "cor/" + name
        if not path.exists():
            args.source.mkdir(parents=True, exist_ok=True)
            urlretrieve(url, path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)
        fps, total, frames = scan(path, model, args.conf)
        duration = round(total / fps, 3)
        counts = []
        for idx, frame, boxes in frames:
            n = sum(in_zone(b, frame.shape[0]) for b in boxes)
            counts.append(n)
            key = f"{number:02}_{idx:04}"
            samples.append(dict(key=key, sec=idx / fps, boxes=len(boxes),
                                person=sum(b[5] == 0 for b in boxes), near=n))
            # Случайная выборка без 12 кадров, по которым подбирался порог.
            if number == 2 and idx in (80, 250, 380, 740, 1030):
                save(out / "errors" / (key + ".jpg"), mark(frame, boxes, key + f"   {idx/fps:.2f} s"))
            if number <= 12 and idx == 250:
                trial = model(frame, conf=0.15, imgsz=480, device="cpu", verbose=False)[0]
                for t in (0.15, 0.30, 0.50):
                    found = [b for b in trial.boxes.data.tolist() if b[4] > t]
                    pilot.append(dict(key=key, conf=t, animal=sum(b[5] == 1 for b in found),
                                      near=sum(in_zone(b, frame.shape[0]) for b in found)))
                continue
            seen += 1
            j = seen - 1 if seen <= 24 else rng.randrange(seen)
            if j < 24:
                row = dict(key=key, boxes=len(boxes), TP="", FP="", FN="", comment="")
                item = (row, mark(frame, boxes, key))
                if j == len(check):
                    check.append(item)
                else:
                    check[j] = item
        stats = dict(clip=number, file=name, frames=total, fps=fps, sec=duration,
                     sampled=len(counts), conf=args.conf, maximum=max(counts))
        for limit in (1, 2):
            intervals = list(find_events(counts, limit))
            seconds = 0
            for a, b in intervals:
                start = round(a * STEP / fps, 3)
                stop = min(round(b * STEP / fps, 3), duration)
                length = round(stop - start, 3)
                seconds += length
                event_id = len(journal) + 1
                pics = []
                for i in (a, a + 1):
                    idx, img, boxes = frames[i]
                    pics.append(mark(img, boxes, f"{number:02}_{idx:04}   {idx / fps:.2f} s"))
                photo = f"events/{event_id:03}.jpg"
                save(out / photo, np.hstack(pics))
                if length <= 1.2:
                    for idx, img, _ in frames[a:b]:
                        plain = img.copy()
                        plain[round(BORDER * img.shape[0]), ::4] = (0, 225, 255)
                        save(out / "boundary" / f"{number:02}_{idx:04}_line.jpg", plain)
                journal.append(dict(id=event_id, clip=number, minimum=limit, start=start,
                                    end=stop, sec=length, peak=max(counts[a:b]), image=photo))
            stats[f"n{limit}"] = len(intervals)
            stats[f"sec{limit}"] = round(seconds, 3)
        stats["url"] = url
        summary.append(stats)
        print(number, name, duration, "с", flush=True)
    write_csv(out / "pilot.csv", pilot)
    write_csv(out / "clips.csv", summary)
    write_csv(out / "counts.csv", samples)
    write_csv(out / "events.csv", journal, ["id","clip","minimum","start","end","sec","peak","image"])
    for row, img in check:
        save(out / "check" / (row["key"] + ".jpg"), img)
    write_csv(out / "check.csv", [row for row, img in check])
    audit = []
    for limit in (1, 2):
        group = [e for e in journal if e["minimum"] == limit]
        for e in random.Random(11 + limit).sample(group, min(6, len(group))):
            audit.append(dict(id=e["id"], image=e["image"], minimum=limit, real="",
                              comment="", sample="случайные", start_ok=""))
    for e in journal:
        if e["sec"] <= 1.2 and not any(r["id"] == e["id"] for r in audit):
            audit.append(dict(id=e["id"], image=e["image"], minimum=e["minimum"], real="",
                              comment="", sample="короткие", start_ok=""))
    if audit:
        write_csv(out / "audit.csv", audit)



def report(out):
    import matplotlib.pyplot as plt
    from io import BytesIO
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    clips = read_csv(out / "clips.csv")
    events = read_csv(out / "events.csv")
    check = read_csv(out / "check.csv")
    audit = read_csv(out / "audit.csv") if events else []
    total = sum(float(c["sec"]) for c in clips)
    seconds = [sum(float(c[f"sec{i}"]) for c in clips) for i in (1, 2)]
    freq = [sum(int(c[f"n{i}"]) for c in clips) for i in (1, 2)]
    checked = all(r["TP"] and r["FP"] and r["FN"] for r in check)
    verified = audit and all(r["real"] in ("0", "1") for r in audit)

    def fmt(x, digits=2):
        return f"{x:.{digits}f}".replace(".", ",")

    doc = Document()
    doc.core_properties.author = "Сташевич Герман Александрович"
    doc.core_properties.title = "Занятость прохода в торговом центре"
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.2)
    section.top_margin = section.bottom_margin = Cm(2)
    for name, size in [("Normal", 12), ("Title", 18), ("Heading 1", 15)]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("000000")
        style.font.bold = name != "Normal"
        style.paragraph_format.space_before = Pt(0 if name != "Heading 1" else 9)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.1
        for attr in list(style.element.rPr.rFonts.attrib):
            if "theme" in attr.lower():
                del style.element.rPr.rFonts.attrib[attr]
        for rule in style.element.xpath("./w:pPr/w:pBdr"):
            rule.getparent().remove(rule)
    foot = section.footer.paragraphs[0]
    foot.alignment = 1
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    foot._p.append(page)

    def table(header, values, widths):
        t = doc.add_table(rows=0, cols=len(header))
        t.autofit = False
        for col, width in zip(t.columns, widths):
            col.width = Cm(width)
        for j, row in enumerate([header] + values):
            tr = t.add_row()
            if j == 0:
                tr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            for i, (cell, value) in enumerate(zip(tr.cells, row)):
                cell.width = Cm(widths[i])
                bg = OxmlElement("w:shd")
                bg.set(qn("w:fill"), "DCE4E9" if j == 0 else ("F0F3F5" if j % 2 else "FAFBFC"))
                cell._tc.get_or_add_tcPr().append(bg)
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
                p.alignment = 0 if i == 0 else 2
                run = p.add_run(str(value))
                run.bold = j == 0
                run.font.size = Pt(11)

    def picture(source, title, width):
        p = doc.add_paragraph()
        p.alignment = 1
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(source, width=Cm(width))
        desc = doc.add_paragraph()
        desc.alignment = 1
        desc.add_run(title).font.size = Pt(11)

    def heading(s):
        doc.add_heading(s, level=1)

    add = doc.add_paragraph
    doc.add_heading("Занятость прохода в торговом центре", level=0)
    add("Практическая работа №11. Сташевич Герман Александрович")
    add("Как часто в ближней части коридора появляются люди и сколько времени там одновременно находятся хотя бы двое? Эти данные нужны администратору торгового центра, чтобы выбрать фрагменты для просмотра.")
    heading("Результат наблюдения")
    add(f"Обработано {len(clips)} записей общей длиной {int(total // 60)} мин {fmt(total % 60)} с. "
        f"По оценке модели, хотя бы один человек находился в зоне {fmt(100*seconds[0]/total,1)} % времени. "
        f"В {freq[1]} эпизодах в зоне одновременно было не меньше двух человек.")
    table(["Условие", "Эпизоды", "Время, с", "Доля времени"],
          [[name, freq[i], fmt(seconds[i]), fmt(100*seconds[i]/total,1)+" %"]
           for i, name in enumerate(["Хотя бы один человек", "Два человека и более"])],
          [6.6, 2.8, 3.2, 4.0])
    heading("Как считались эпизоды")
    add("Камера направлена вдоль коридора. Граница зоны проходит на 55 % высоты кадра от верхнего края. "
        "Положение человека определял по нижней границе рамки. Зелёным отмечены люди в зоне, голубым — за её пределами. Красным показаны другие классы.")
    add(f"Модель YOLO26 проверяла каждый десятый кадр (шаг 0,4 с) с порогом {fmt(float(clips[0]['conf']))}. "
        "Два срабатывания подряд открывают эпизод с первого из них. Один пропуск внутри эпизода допускается. "
        "После двух пропусков отсчёт заканчивается на первом из них. На границе файлов расчёт начинается заново.")
    add("Интервалы с двумя и более людьми уже включены в первую строку. "
        "Один посетитель может появиться в нескольких эпизодах.")
    if events:
        ex = max(events, key=lambda r: (int(r["minimum"]), float(r["sec"])))
        picture(str(out / ex["image"]),
                f"Рисунок 1. Начало эпизода №{ex['id']}, запись №{ex['clip']}, "
                f"{fmt(float(ex['start']))} с и {fmt(float(ex['start']) + 0.4)} с", 15)
    add("Источник кадров и записей — EC Funded CAVIAR project, IST 2001 37540. "
        "https://homepages.inf.ed.ac.uk/rbf/CAVIAR/ (CC BY-SA). На кадры нанесены рамки и граница зоны.").runs[0].font.size = Pt(10.5)

    doc.add_page_break()
    doc.add_heading("Сравнение записей", level=0)
    best = max(clips, key=lambda r: float(r["sec2"]) / float(r["sec"]))
    add(f"Наибольшая доля времени с двумя и более людьми в зоне была на записи №{best['clip']} "
        f"({best['file']}). Это {fmt(float(best['sec2']))} с из {fmt(float(best['sec']))} с, "
        f"или {fmt(100 * float(best['sec2']) / float(best['sec']),1)} %. ")
    fig, ax = plt.subplots(figsize=(8, 2.7))
    x = np.arange(1, len(clips)+1)
    for n, label, color in [(1, "Один человек", "#9bbacb"), (2, "Двое и более", "#24566b")]:
        ax.bar(x, [100*float(c[f"sec{n}"])/float(c["sec"]) for c in clips],
               color=color, width=.66, label=label)
    ax.set_xticks(x)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Доля времени, %")
    ax.set_xlabel("Номер записи")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5,1))
    buf = BytesIO()
    fig.tight_layout(pad=.35)
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    buf.seek(0)
    picture(buf, "Рисунок 2. Доля времени с одним и с несколькими людьми в зоне", 16.3)
    heading("Продолжительность и число эпизодов")
    vals = [[c["clip"], fmt(float(c["sec"])), c["n1"], fmt(float(c["sec1"])),
             c["n2"], fmt(float(c["sec2"]))] for c in clips]
    vals.append(["Всего", fmt(total), freq[0], fmt(seconds[0]), freq[1], fmt(seconds[1])])
    table(["Запись", "Длина, с", "Эп. ≥ 1", "≥ 1, с", "Эп. ≥ 2", "≥ 2, с"],
          vals, [2.3, 3, 2.7, 2.8, 2.8, 3])
    add("Файлы перечислены в clips.csv. Время в events.csv отсчитывается от начала каждой записи. По этим фрагментам нельзя судить о посещаемости за день.")

    if checked and verified:
        doc.add_page_break()
        doc.add_heading("Проверка на видеозаписях", level=0)
        tp, fp, fn = [sum(int(r[k]) for r in check) for k in ("TP", "FP", "FN")]
        for r in check:
            if int(r["TP"]) + int(r["FP"]) != int(r["boxes"]):
                raise ValueError("Проверьте строку " + r["key"])
        precision = tp / (tp+fp) if tp+fp else 0
        recall = tp / (tp+fn) if tp+fn else 0
        add(f"Проверил {len(check)} случайных кадров целиком, включая дальнюю часть коридора. "
            f"Верных рамок — {tp}, лишних — {fp}, пропущенных людей — {fn}. "
            "Одну рамку сопоставлял только с одним человеком. Повторную рамку и ошибочный класс считал лишними.")
        table(["Показатель", "Тест", "Видео", "Расчёт на видео"],
              [["Precision", "65,71 %", fmt(precision*100)+" %", f"{tp} / {tp+fp}"],
               ["Recall", "47,19 %", fmt(recall*100)+" %", f"{tp} / {tp+fn}"]], [5,3,3,5.6])
        heading("Проверка журнала")
        correct = sum(int(r["real"]) for r in audit)
        n_random = sum(r["sample"] == "случайные" for r in audit)
        n_short = len(audit) - n_random
        add(f"Подтвердилось {correct} из {len(audit)} эпизодов. Сначала проверил по первым двум кадрам "
            f"{n_random} случайных событий, поровну для каждого условия. Затем проверил все отсчёты "
            f"ещё в {n_short} эпизодах длиной до 1,2 с. Из-за отдельного отбора коротких эпизодов "
            "эту долю нельзя переносить на весь журнал.")
        groups = []
        for limit in ["1", "2"]:
            part = [r for r in audit if r["minimum"] == limit]
            ok = sum(int(r["real"]) for r in part)
            groups.append(["Хотя бы один" if limit == "1" else "Двое и более", len(part), ok, len(part)-ok])
        table(["Условие", "Проверено", "Подтвердилось", "Ложные"], groups, [5.3,3.5,4.6,3.2])
        example = min(audit, key=lambda r: int(r["real"]))
        picture(str(out / example["image"]), f"Рисунок 3. Эпизод №{example['id']}. "+example["comment"], 15.4)
        heading("Выводы")
        for r in audit:
            if r != example and (r["real"] == "0" or r.get("start_ok") == "0"):
                add(f"Эпизод №{r['id']}. {r['comment']}")
        add("Чтобы рамка реже пересекала линию раньше человека, можно ввести отступ в несколько пикселей и повторить проверку.")
        add("На тесте метрики усреднялись по трём классам. В коридоре встречались только люди, а рамки я проверял вручную при одном пороге. Разницу нельзя считать приростом качества модели.")
        add("Журнал подходит для поиска групп рядом с камерой. "
            "Вдали и при перекрытии фигур модель пропускает людей. "
            "Для точного подсчёта посетителей нужны отслеживание траекторий и проверка спорных кадров вручную.")
    doc.save(out / "11.docx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("video"))
    parser.add_argument("--model", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("result"))
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        if (args.out / "check.csv").exists():
            parser.error("Укажите новую папку --out или используйте --report-only")
        observe(args)
    report(args.out)
    print("Отчёт сохранён в", args.out / "11.docx")

