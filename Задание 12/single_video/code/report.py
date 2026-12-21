"""Сопоставление журнала со сценарием и отчёт Word."""

from collections import Counter
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from scipy.optimize import linear_sum_assignment

from faces import UNKNOWN


TYPES = {"phone_usage": "Телефон", "sleeping": "Голова на парте", "drink": "Напиток", "food": "Еда"}
CHECKS = (
    ("script", "Нарушений по сценарию"),
    ("matched", "Обнаружено системой"),
    ("false", "Ложных нарушений"),
    ("missed", "Пропущено системой"),
    ("correct_person", "Нарушитель определён верно"),
    ("wrong_person", "Нарушитель определён неверно"),
    ("known_rejected", "«Неизвестный» при наличии студента в базе"),
)


def clock(seconds):
    ticks = round(seconds * 100)
    minutes, ticks = divmod(ticks, 6000)
    sec, rest = divmod(ticks, 100)
    return f"{minutes:02d}:{sec:02d}.{rest:02d}"


def temporal_iou(a, b):
    overlap = min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"])
    span = max(a["end_s"], b["end_s"]) - min(a["start_s"], b["start_s"])
    return max(0, overlap) / span if span > 0 else 0.0


def match_events(expected, found):
    scores = np.zeros((len(expected), len(found)))
    for i, reference in enumerate(expected):
        for j, event in enumerate(found):
            if reference["type"] == event["type"]:
                scores[i, j] = temporal_iou(reference, event)
    valid = scores >= 0.3
    weights = np.where(valid, len(expected) + len(found) + 1 + scores, 0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return {int(i): (int(j), float(scores[i, j])) for i, j in zip(rows, cols) if valid[i, j]}


def compare_scenario(path, session, events, out):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
        stream.seek(0)
        fields = csv.DictReader(stream, delimiter=";" if ";" in header else ",")
        if not {"type", "start_s", "end_s", "person"}.issubset(fields.fieldnames or []):
            raise ValueError("В сценарии нужны колонки type, start_s, end_s и person")
        expected = []
        for line_number, row in enumerate(fields, 2):
            ref = {"type": row["type"].strip(), "start_s": float(row["start_s"]),
                   "end_s": float(row["end_s"]), "person": row["person"].strip()}
            if ref["type"] not in TYPES or not 0 <= ref["start_s"] < ref["end_s"] or not ref["person"]:
                raise ValueError(f"Проверьте тип, интервал и участника сценария в строке {line_number}")
            expected.append(ref)
    matches = match_events(expected, events)
    selected = {j for j, _ in matches.values()}
    tested_face = session["face_checked"]
    summary = {"script": len(expected), "matched": len(matches), "false": len(events) - len(matches),
               "missed": len(expected) - len(matches),
               **dict.fromkeys(("correct_person", "wrong_person", "known_rejected"), 0 if tested_face else None)}
    all_rows = []
    for i, reference in enumerate(expected):
        columns = {"type": reference["type"], "expected_start_s": reference["start_s"],
                   "expected_end_s": reference["end_s"], "expected_person": reference["person"]}
        if i not in matches:
            all_rows.append({**columns, "event_status": "Пропущено"})
            continue
        j, overlap = matches[i]
        event = events[j]
        person = event.get("person")
        identity_status = "Не проверялось"
        if tested_face:
            if person == reference["person"]:
                identity_status = "Верно"
                summary["correct_person"] += 1
            elif person == UNKNOWN:
                if reference["person"] in session.get("registered_people", []):
                    identity_status = "Из базы, но не опознан"
                    summary["known_rejected"] += 1
                else:
                    identity_status = "Участника нет в базе"
            else:
                identity_status = "Перепутан участник"
                summary["wrong_person"] += 1
        all_rows.append({**columns, "id": event["id"], "found_start_s": event["start_s"],
                         "found_end_s": event["end_s"], "found_person": person,
                         "iou": round(overlap, 3), "event_status": "Найдено", "identity_status": identity_status})
    for j, event in enumerate(events):
        if j not in selected:
            all_rows.append({"type": event["type"], "id": event["id"], "found_start_s": event["start_s"],
                             "found_end_s": event["end_s"], "event_status": "Ложное", "found_person": event.get("person")})

    headers = ["type", "expected_start_s", "expected_end_s", "expected_person", "id", "found_start_s",
               "found_end_s", "found_person", "iou", "event_status", "identity_status"]
    with (out / "scenario_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, delimiter=";")
        writer.writeheader()
        writer.writerows(all_rows)
    return summary


def two_columns(doc, headings, rows):
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.autofit = False
    table.columns[0].width, table.columns[1].width = Cm(11.8), Cm(4.0)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for i, text in enumerate(headings):
        cell = table.rows[0].cells[i]
        cell.paragraphs[0].add_run(text).bold = True
    for label, result in rows:
        cells = table.add_row().cells
        cells[0].text, cells[1].text = str(label), str(result)
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        row.cells[0].width, row.cells[1].width = Cm(11.8), Cm(4.0)
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(3)
                paragraph.paragraph_format.space_after = Pt(3)
    return table


def new_report():
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2)
    section.left_margin = section.right_margin = Cm(2.5)
    normal = doc.styles["Normal"]
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(5)
    for name in ("Normal", "Title", "Heading 1", "Heading 2", "Caption"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor.from_string("000000")
        style.font.size = Pt({"Title": 18, "Heading 1": 15, "Heading 2": 13, "Caption": 10}.get(name, 12))
        style.font.bold = name.startswith("Heading") or name == "Title"
        rpr = style.element.get_or_add_rPr()
        fonts = rpr.rFonts
        if fonts is not None:
            for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                fonts.attrib.pop(qn(f"w:{attr}"), None)
            fonts.set(qn("w:eastAsia"), "Times New Roman")
        for border in style.element.xpath("./w:pPr/w:pBdr/w:bottom"):
            border.set(qn("w:val"), "nil")
    return doc


def evidence_picture(parent, file, width):
    paragraph = parent.add_paragraph() if hasattr(parent, "add_picture") else parent.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(file), width=Cm(width))


def save_report(out, session, events, summary):
    doc = new_report()
    demo = session["mode"] == "demo"
    doc.add_heading("Мониторинг дисциплины на занятиях", 0)
    started = datetime.fromisoformat(session["started"])
    ended = datetime.fromisoformat(session["ended"])
    if demo:
        doc.add_paragraph("Демонстрационный прогон на рисованной сцене. В отчёте указаны результаты работы программы на этом видео.")
    if session["mode"] == "single_video":
        doc.add_paragraph("Работа №12. Сташевич Герман Александрович. В записи один участник, в журнале он обозначен P1.")
    source_info = (f"Источник — {session['source']}, {session['width']} × {session['height']} пикселей, "
                   f"{session['fps']:g} кадр/с. Длительность — {clock(session['duration_s'])}.")
    date_label = "Наблюдение" if session["live"] else "Обработка записи"
    doc.add_paragraph(f"{date_label} {started:%d.%m.%Y}, {started:%H:%M:%S}–{ended:%H:%M:%S}. {source_info}")
    doc.add_paragraph(f"Модель — {session['model']}. Порог уверенности — {session['conf']:.2f}. "
                      f"Проверка кадра каждые {session['interval_s']:g} с. "
                      f"До и после события добавляется по {session['pre_s']:g} с, если они есть в записи.")
    rules = ", ".join(f"{TYPES[kind].lower()} {rule[0]:g}/{rule[1]:g} с" for kind, rule in session["rules"].items())
    doc.add_paragraph(f"Пороги подтверждения и окончания — {rules}.")
    if session["face_checked"]:
        doc.add_paragraph(f"Модель лиц — {session.get('face_model', 'InsightFace')}. "
                          f"Минимальная ширина лица — {session['face_min_width']} пикселей. "
                          f"Порог сходства — {session['face_threshold']:.3f}.")
        calibration = session.get("face_calibration")
        if calibration and calibration["other_count"] == 0:
            lower, upper = calibration["same_range"]
            doc.add_paragraph(f"Сходство на {calibration['same_count']} отложенных кадрах участника — "
                              f"от {lower:.3f} до {upper:.3f}. В записи один человек, поэтому проверка на чужих лицах недоступна.")
    else:
        doc.add_paragraph("Распознавание лиц в этом прогоне не проводилось.")

    doc.add_heading("Сводка", level=1)
    counts = Counter(event["type"] for event in events)
    doc.add_paragraph(f"Всего отмечено событий — {len(events)}. "
                      + ", ".join(f"{label.lower()} — {counts[kind]}" for kind, label in TYPES.items()) + ".")
    if session["face_checked"]:
        people = Counter(event["person"] for event in events)
        rows = [(name, count) for name, count in sorted(people.items()) if name != UNKNOWN]
        rows.append((UNKNOWN, people[UNKNOWN]))
        two_columns(doc, ("Участник", "Число событий"), rows)

    if summary is not None:
        doc.add_heading("Сравнение со сценарием", level=1)
        if session["mode"] == "single_video":
            doc.add_paragraph("Таймкоды отметил вручную при просмотре исходного файла. Для совпадения нужен тот же класс "
                              "и временное IoU от 0,30. Из этого же видео взяты кадры для обучения, поэтому прогон показывает "
                              "работу системы в этой съёмке. Длительность по заданию — от 20 минут.")
        two_columns(doc, ("Показатель", "Значение"),
                    [(title, summary[key] if summary[key] is not None else "Не проверялось") for key, title in CHECKS])

    doc.add_heading("Фрагменты событий", level=1)
    figure = 0
    for event in events:
        doc.add_heading(f"{event['id']}. {TYPES[event['type']]}", level=2)
        person = event.get("person", "Не проверялось")
        score = event.get("similarity")
        match = f", сходство {score:.3f}" if score is not None else ""
        metadata = doc.add_paragraph(f"{clock(event['start_s'])}–{clock(event['end_s'])}, "
                                     f"{event['duration_s']:g} с. Участник — {person}{match}.")
        metadata.paragraph_format.keep_with_next = True
        path = doc.add_paragraph(f"Видео — {event['clip']}.")
        path.paragraph_format.keep_with_next = True
        if event.get("face"):
            table = doc.add_table(rows=1, cols=2)
            table.autofit = False
            table.columns[0].width, table.columns[1].width = Cm(11.5), Cm(4.0)
            table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            evidence_picture(table.cell(0, 0), out / event["frame"], 10.8)
            evidence_picture(table.cell(0, 1), out / event["face"], 3.2)
        else:
            evidence_picture(doc, out / event["frame"], 10.8)
        figure += 1
        cap = doc.add_paragraph(f"Рисунок {figure}. Кадр с рамкой" + (" и найденное лицо" if event.get("face") else ""), "Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if not events:
        doc.add_paragraph("Журнал пуст.")
    doc.add_paragraph("Преподаватель проверяет исходный фрагмент и принимает решение по каждому событию.")
    doc.save(out / "12.docx")
