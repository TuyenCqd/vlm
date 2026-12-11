#!/usr/bin/env python3
"""Build the briefing deck. Images come from this folder."""

from __future__ import annotations

import html
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "finetune-phantom-punching-va-tailgating.pptx"
EMU = 914400
SW, SH = 13.333333, 7.5

NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def e(inches: float) -> int:
    return int(round(inches * EMU))


def x(text: str) -> str:
    return html.escape(text, quote=False)


class Slide:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.images: list[tuple[str, Path]] = []
        self._nid = 1

    def nid(self) -> int:
        self._nid += 1
        return self._nid

    def rect(self, x0, y0, w, h, fill, line=None) -> None:
        ln = "<a:ln><a:noFill/></a:ln>" if not line else f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
        self.parts.append(
            f"""<p:sp><p:nvSpPr><p:cNvPr id="{self.nid()}" name="r"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
            <p:spPr><a:xfrm><a:off x="{e(x0)}" y="{e(y0)}"/><a:ext cx="{e(w)}" cy="{e(h)}"/></a:xfrm>
            <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
            <a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>{ln}</p:spPr>
            <p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody></p:sp>"""
        )

    def text(self, x0, y0, w, h, lines, anchor="t") -> None:
        paragraphs = []
        for line in lines:
            runs = []
            for run in line["runs"]:
                bold = ' b="1"' if run.get("bold") else ""
                runs.append(
                    f'<a:r><a:rPr lang="vi-VN" sz="{int(run.get("size", 16) * 100)}" dirty="0"{bold}>'
                    f'<a:solidFill><a:srgbClr val="{run.get("color", "1F2933")}"/></a:solidFill>'
                    f'<a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/></a:rPr>'
                    f"<a:t>{x(run['text'])}</a:t></a:r>"
                )
            align = line.get("align", "l")
            before = int(line.get("before", 0) * 100)
            after = int(line.get("after", 4) * 100)
            paragraphs.append(f'<a:p><a:pPr algn="{align}" marL="0"><a:spcBef><a:spcPts val="{before}"/></a:spcBef><a:spcAft><a:spcPts val="{after}"/></a:spcAft></a:pPr>{"".join(runs)}</a:p>')
        self.parts.append(
            f"""<p:sp><p:nvSpPr><p:cNvPr id="{self.nid()}" name="t"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
            <p:spPr><a:xfrm><a:off x="{e(x0)}" y="{e(y0)}"/><a:ext cx="{e(w)}" cy="{e(h)}"/></a:xfrm>
            <a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>
            <p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="{anchor}"/>
            <a:lstStyle/>{"".join(paragraphs)}</p:txBody></p:sp>"""
        )

    def pic(self, path: Path, x0, y0, w, h) -> None:
        rid = f"rId{len(self.images) + 2}"
        self.images.append((rid, path))
        self.parts.append(
            f"""<p:pic><p:nvPicPr><p:cNvPr id="{self.nid()}" name="p"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>
            <p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
            <p:spPr><a:xfrm><a:off x="{e(x0)}" y="{e(y0)}"/><a:ext cx="{e(w)}" cy="{e(h)}"/></a:xfrm>
            <a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>"""
        )

    def xml(self) -> str:
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    {"".join(self.parts)}
  </p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def line(text, size=16, bold=False, color="1F2933", align="l", before=0, after=4):
    return {"align": align, "before": before, "after": after, "runs": [{"text": text, "size": size, "bold": bold, "color": color}]}


def chrome(slide: Slide, title: str, page: int, total: int) -> None:
    slide.rect(0, 0, SW, SH, "F4F6F8")
    slide.rect(0, 0, SW, 0.08, "1B3A4B")
    slide.text(0.48, 0.22, 11.5, 0.55, [line(title, 28, True, "1B3A4B", after=0)])
    slide.rect(0, 7.28, SW, 0.22, "E7EEF2")
    slide.text(0.48, 7.28, 8, 0.22, [line("Vision Guard  ·  Qwen3-VL-2B", 11, False, "5C6B73", after=0)], anchor="ctr")
    slide.text(11.2, 7.28, 1.7, 0.22, [line(f"{page} / {total}", 11, False, "5C6B73", "r", after=0)], anchor="ctr")


def build() -> list[Slide]:
    total = 13
    slides = []

    s = Slide()
    s.rect(0, 0, SW, SH, "1B3A4B")
    s.rect(0, 0, 0.18, SH, "C4A35A")
    s.text(0.7, 1.7, 12, 1.6, [
        line("Nhận diện vi phạm tại cổng tốc độ", 20, False, "C4A35A", after=8),
        line("Phantom punching và tailgating", 40, True, "FFFFFF", after=0),
    ])
    s.text(0.7, 4.0, 11, 1.2, [
        line("Mô hình sinh mô tả clip, rồi một lớp tuyến tính đọc vector để quyết định vi phạm.", 18, False, "E7EEF2", after=0),
    ])
    s.text(0.7, 5.7, 11, 0.6, [
        line("Qwen3-VL-2B   ·   LoRA, adapter only   ·   Lớp logistic trên vector 2.048 chiều", 16, False, "FFFFFF", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Cùng một cổng, hai bài toán", 2, total)
    s.pic(ROOT / "scene-layout.jpg", 0.4, 1.15, 7.3, 4.11)
    s.rect(7.95, 1.15, 4.95, 2.35, "FFFFFF", "E5E7EB")
    s.rect(7.95, 1.15, 0.1, 2.35, "9B2C2C")
    s.text(8.25, 1.3, 4.45, 2.05, [
        line("Phantom punching", 18, True, "9B2C2C", after=6),
        line("Người từ sảnh quẹt đầu đọc, đèn xanh, rồi không đi qua khe.", 15, False, "1F2933", after=0),
    ])
    s.rect(7.95, 3.7, 4.95, 2.35, "FFFFFF", "E5E7EB")
    s.rect(7.95, 3.7, 0.1, 2.35, "1F6F8B")
    s.text(8.25, 3.85, 4.45, 2.05, [
        line("Tailgating", 18, True, "1F6F8B", after=6),
        line("Hai người khác nhau đi hết cùng một khe, cùng chiều, cùng một lần mở cánh, cách nhau tối đa 2 giây.", 15, False, "1F2933", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Mỗi mẫu là một clip khoảng 10 giây", 3, total)
    cards = [
        ("10 giây", "Độ dài mỗi clip"),
        ("2 fps", "Khoảng 22 khung hình"),
        ("2 camera", "Camera 28 và camera 30"),
        ("JSON", "Nhãn do người review"),
    ]
    for i, (big, small) in enumerate(cards):
        x0 = 0.45 + i * 3.2
        s.rect(x0, 1.35, 3.0, 2.15, "FFFFFF", "E5E7EB")
        s.text(x0 + 0.2, 1.6, 2.6, 1.7, [
            line(big, 28, True, "1B3A4B", after=8),
            line(small, 15, False, "5C6B73", after=0),
        ])
    s.text(0.5, 3.8, 12.3, 2.8, [
        line("Positive gần như toàn clip dựng. Trong 36 clip vi phạm của phantom punching, chỉ một clip là CCTV thật.", 18, False, "1F2933", after=10),
        line("Negative là CCTV ngày 11/11 và 12/11, đã rà và không có vi phạm.", 18, False, "1F2933", after=10),
        line("Hai bài dùng chung nhiều clip, nhưng nhãn độc lập.", 18, False, "1F2933", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Mô hình trả về sự kiện, rồi mới suy ra vi phạm", 4, total)
    s.rect(0.45, 1.25, 6.1, 5.5, "FFFFFF", "E5E7EB")
    s.text(0.7, 1.45, 5.6, 5.1, [
        line("Phantom punching", 18, True, "1B3A4B", after=8),
        line("Một punch: người, thời điểm đèn xanh, khe, enter.", 16, False, "1F2933", after=8),
        line("enter = true khi chính người đó đi hết qua đúng khe.", 16, False, "1F2933", after=6),
        line("enter = false khi dùng đầu đọc rồi quay lại.", 16, False, "1F2933", after=8),
        line("violation = true khi có ít nhất một enter = false.", 16, True, "9B2C2C", after=0),
    ])
    s.rect(6.8, 1.25, 6.1, 5.5, "FFFFFF", "E5E7EB")
    s.text(7.05, 1.45, 5.6, 5.1, [
        line("Tailgating", 18, True, "1B3A4B", after=8),
        line("Một pass: người, thời điểm rời khe, khe, chiều, lần mở cánh.", 16, False, "1F2933", after=8),
        line("Vi phạm khi đủ cả bốn điểm:", 16, False, "1F2933", after=6),
        line("khác người, cùng khe, cùng chiều, cùng lần mở,", 16, False, "1F2933", after=4),
        line("và hai thời điểm cách nhau tối đa 2 giây.", 16, True, "1F6F8B", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Phantom punching: quẹt thẻ rồi không vào", 5, total)
    s.pic(ROOT / "phantom-overlay.jpg", 0.4, 1.15, 7.4, 4.16)
    s.text(8.05, 1.2, 4.85, 5.4, [
        line("Quy tắc cần nhớ", 18, True, "1B3A4B", after=10),
        line("Chỉ người đi từ sảnh vào mới có thể là punch.", 16, False, "1F2933", after=8),
        line("Phải thấy lưng lúc tới đầu đọc, rồi mặt lúc quay lại.", 16, False, "1F2933", after=8),
        line("Người đi từ trong ra không bao giờ là punch.", 16, False, "1F2933", after=8),
        line("Clip này là clip dựng, không phải CCTV vận hành.", 15, False, "5C6B73", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Mười một vòng train: nhớ vi phạm thì dễ báo nhầm", 6, total)
    s.pic(ROOT / "chart-versions.png", 0.3, 1.15, 9.2, 4.43)
    s.rect(9.8, 1.3, 3.15, 5.3, "FFFFFF", "E5E7EB")
    s.text(10.0, 1.5, 2.8, 4.9, [
        line("Bộ so sánh", 16, True, "1B3A4B", after=8),
        line("136 clip: 36 positive và 100 negative.", 14, False, "1F2933", after=10),
        line("v6 đúng 35/36 positive nhưng negative chỉ còn 51/100.", 14, False, "9B2C2C", after=10),
        line("v11 cao nhất: 130/136. Positive 33/36, negative 97/100.", 14, False, "1B7A3A", after=10),
        line("Loss thấp không có nghĩa bản đó tốt.", 14, True, "1B3A4B", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Vector lấy ở layer ngôn ngữ thứ 28", 7, total)
    steps = ["Video", "Thị giác, 24 block", "Ghép vào chuỗi", "Layer 1 đến 27", "Layer 28", "Token cuối"]
    for i, label in enumerate(steps):
        x0 = 0.38 + i * 2.16
        fill = "1B3A4B" if i == 4 else "FFFFFF"
        color = "FFFFFF" if i == 4 else "1B3A4B"
        s.rect(x0, 1.55, 1.95, 1.25, fill, "1B3A4B")
        s.text(x0 + 0.08, 1.7, 1.8, 0.95, [line(label, 13, True, color, "ctr", after=0)], anchor="ctr")
        if i < len(steps) - 1:
            s.text(x0 + 1.9, 1.9, 0.28, 0.45, [line("›", 20, True, "1F6F8B", "ctr", after=0)])
    s.rect(0.45, 3.5, 12.4, 3.2, "FFFFFF", "E5E7EB")
    s.text(0.75, 3.75, 11.8, 2.8, [
        line("Không lấy từ bộ mã hóa hình. Không lấy từ đầu sinh chữ.", 18, True, "1B3A4B", after=12),
        line("Một lượt forward, cùng prompt lúc train. Vector là hidden state của token cuối, ngay trước khi mô hình viết JSON.", 17, False, "1F2933", after=10),
        line("2.048 chiều. Vector thô gần như cùng hướng, nên phải trừ trung bình trước khi so cosine.", 17, False, "1F2933", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Lớp tuyến tính đọc vector đã lưu", 8, total)
    formulas = [
        ("1", "Chuẩn hóa", "z = (x − mean) / std"),
        ("2", "Một phép nhân", "logit = z · w + b"),
        ("3", "Xác suất", "p = sigmoid(logit)"),
    ]
    for i, (num, title, formula) in enumerate(formulas):
        y0 = 1.25 + i * 1.45
        s.rect(0.5, y0, 8.3, 1.25, "FFFFFF", "E5E7EB")
        s.rect(0.5, y0, 0.7, 1.25, "1B3A4B")
        s.text(0.5, y0, 0.7, 1.25, [line(num, 22, True, "FFFFFF", "ctr", after=0)], anchor="ctr")
        s.text(1.45, y0 + 0.15, 7.0, 1.0, [
            line(title, 14, False, "5C6B73", after=2),
            line(formula, 22, True, "1B3A4B", after=0),
        ])
    s.rect(9.05, 1.25, 3.8, 4.35, "1B3A4B")
    s.text(9.3, 1.5, 3.35, 3.9, [
        line("Quyết định", 16, False, "C4A35A", after=10),
        line("p từ 0,5 trở lên thì là vi phạm.", 18, True, "FFFFFF", after=14),
        line("Chỉ học 2.049 số: w và một bias. Adapter giữ nguyên.", 15, False, "E7EEF2", after=12),
        line("Fit trên CPU khoảng 48 giây.", 15, False, "E7EEF2", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Phantom punching: lớp vector gỡ hết báo nhầm", 9, total)
    s.pic(ROOT / "chart-false-alarms.png", 0.25, 1.35, 7.5, 4.74)
    s.text(8.1, 1.3, 4.8, 5.3, [
        line("Cả hai ngày không có vi phạm.", 16, True, "1B3A4B", after=12),
        line("Vote top-5, ngưỡng 0,6, là bước trung gian. Ngày 12 vẫn thêm 4 báo nhầm.", 16, False, "1F2933", after=12),
        line("Lớp vector không thêm clip nào.", 16, False, "1B7A3A", after=12),
        line("28/36 positive đã nằm trong tập học. Chưa có positive CCTV của một ngày mới.", 16, False, "9B2C2C", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Tailgating: hai người cùng một lượt qua khe", 10, total)
    s.pic(ROOT / "tailgate-overlay.jpg", 0.4, 1.15, 7.4, 4.16)
    s.text(8.05, 1.2, 4.85, 5.4, [
        line("Đủ bốn điều kiện", 18, True, "1B3A4B", after=10),
        line("Hai người khác nhau.", 16, False, "1F2933", after=6),
        line("Cùng khe.", 16, False, "1F2933", after=6),
        line("Cùng chiều.", 16, False, "1F2933", after=6),
        line("Cùng một lần mở cánh, cách nhau tối đa 2 giây.", 16, False, "1F2933", after=12),
        line("Khác khe hoặc ngược chiều thì không vi phạm.", 15, False, "5C6B73", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Tailgating: văn bản còn báo nhầm, lớp vector thì không", 11, total)
    s.pic(ROOT / "chart-tailgate.png", 0.4, 1.55, 6.3, 4.33)
    s.rect(7.2, 1.35, 5.65, 5.15, "FFFFFF", "E5E7EB")
    s.text(7.45, 1.55, 5.2, 4.8, [
        line("Clip vi phạm", 16, True, "1B3A4B", after=6),
        line("Văn bản đúng 20/25.", 18, False, "1F2933", after=12),
        line("Lớp vector trên holdout", 16, True, "1B3A4B", after=6),
        line("Đúng 7/8. Sót tail_gating_v2, xác suất 0,043.", 18, False, "9B2C2C", after=12),
        line("Bốn clip chữ gọi sai khác vẫn được lớp vector đưa lên xác suất 1, dù không nằm trong tập fit.", 16, False, "1F2933", after=0),
    ])
    slides.append(s)

    s = Slide()
    chrome(s, "Một clip được chấm qua hai bước", 12, total)
    steps = [
        ("1", "Sinh JSON", "Adapter của đúng bài đọc clip 10 giây, 2 khung hình mỗi giây, và viết các sự kiện."),
        ("2", "Tính xác suất", "Vector token cuối đi qua lớp tuyến tính. Ngưỡng là 0,5."),
        ("3", "Ghép nhãn", "Từ 0,5 trở lên thì lấy lớp vector. Thấp hơn thì giữ cờ violation của văn bản."),
    ]
    for i, (num, title, body) in enumerate(steps):
        x0 = 0.4 + i * 4.25
        s.rect(x0, 1.7, 4.0, 4.3, "FFFFFF", "E5E7EB")
        s.rect(x0, 1.7, 4.0, 0.9, "1B3A4B")
        s.text(x0 + 0.25, 1.85, 3.5, 0.65, [line(f"{num}   {title}", 20, True, "FFFFFF", after=0)], anchor="ctr")
        s.text(x0 + 0.3, 2.9, 3.4, 2.7, [line(body, 16, False, "1F2933", after=0)])
    slides.append(s)

    s = Slide()
    chrome(s, "Việc còn lại", 13, total)
    items = [
        ("1", "Thu vi phạm thật", "Ưu tiên CCTV không dựng. Để clip mới ngoài tập fit, nếu không độ chính xác không còn là phép đo."),
        ("2", "Giữ case đang sai", "Với tailgating, tail_gating_v2 vẫn dưới ngưỡng. Không đưa clip này vào tập fit khi đo lần sau."),
        ("3", "Lấy vector nhanh hơn", "Lần sinh chữ hiện không trả vector, nên mỗi clip phải chạy thêm một lượt forward."),
    ]
    for i, (num, title, body) in enumerate(items):
        y0 = 1.25 + i * 1.85
        s.rect(0.5, y0, 12.35, 1.7, "FFFFFF", "E5E7EB")
        s.rect(0.5, y0, 0.85, 1.7, "1B3A4B")
        s.text(0.5, y0, 0.85, 1.7, [line(num, 26, True, "FFFFFF", "ctr", after=0)], anchor="ctr")
        s.text(1.6, y0 + 0.25, 10.9, 1.3, [
            line(title, 20, True, "1B3A4B", after=4),
            line(body, 16, False, "1F2933", after=0),
        ])
    slides.append(s)
    return slides


THEME = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="{NS_A}" name="Brief">
  <a:themeElements>
    <a:clrScheme name="Brief">
      <a:dk1><a:srgbClr val="1F2933"/></a:dk1>
      <a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="1B3A4B"/></a:dk2>
      <a:lt2><a:srgbClr val="F4F6F8"/></a:lt2>
      <a:accent1><a:srgbClr val="1F6F8B"/></a:accent1>
      <a:accent2><a:srgbClr val="1B7A3A"/></a:accent2>
      <a:accent3><a:srgbClr val="C4A35A"/></a:accent3>
      <a:accent4><a:srgbClr val="9B2C2C"/></a:accent4>
      <a:accent5><a:srgbClr val="5C6B73"/></a:accent5>
      <a:accent6><a:srgbClr val="8A6A12"/></a:accent6>
      <a:hlink><a:srgbClr val="1F6F8B"/></a:hlink>
      <a:folHlink><a:srgbClr val="9B2C2C"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="Arial">
      <a:majorFont><a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/></a:majorFont>
      <a:minorFont><a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="Brief">
      <a:fillStyleLst>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
      </a:fillStyleLst>
      <a:lnStyleLst>
        <a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>
        <a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>
        <a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>
      </a:lnStyleLst>
      <a:effectStyleLst>
        <a:effectStyle><a:effectLst/></a:effectStyle>
        <a:effectStyle><a:effectLst/></a:effectStyle>
        <a:effectStyle><a:effectLst/></a:effectStyle>
      </a:effectStyleLst>
      <a:bgFillStyleLst>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
        <a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
      </a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
  <a:objectDefaults/>
  <a:extraClrSchemeLst/>
</a:theme>"""

MASTER = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
  </p:spTree></p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rIdLayout"/></p:sldLayoutIdLst>
</p:sldMaster>"""

LAYOUT = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}" type="blank" preserve="1">
  <p:cSld name="Blank"><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
  </p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>"""


def rels(pairs: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f'<Relationship Id="{rid}" Type="{typ}" Target="{target}"/>' for rid, typ, target in pairs
    )
    return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{NS_R}">{body}</Relationships>'


def main() -> None:
    slides = build()
    sld_ids = []
    presentation_rels = [
        ("rIdMaster", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster", "slideMasters/slideMaster1.xml")
    ]
    files: dict[str, bytes] = {}
    for index, slide in enumerate(slides, start=1):
        rid = f"rId{index}"
        sld_ids.append(f'<p:sldId id="{255 + index}" r:id="{rid}"/>')
        presentation_rels.append((rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide", f"slides/slide{index}.xml"))
        files[f"ppt/slides/slide{index}.xml"] = slide.xml().encode()
        slide_rels = [("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml")]
        for image_rid, path in slide.images:
            slide_rels.append((image_rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", f"../media/{path.name}"))
            files[f"ppt/media/{path.name}"] = path.read_bytes()
        files[f"ppt/slides/_rels/slide{index}.xml.rels"] = rels(slide_rels).encode()

    files["ppt/presentation.xml"] = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}" saveSubsetFonts="1">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rIdMaster"/></p:sldMasterIdLst>
  <p:sldIdLst>{"".join(sld_ids)}</p:sldIdLst>
  <p:sldSz cx="{e(SW)}" cy="{e(SH)}" type="widescreen"/>
  <p:notesSz cx="{e(SH)}" cy="{e(SW)}"/>
</p:presentation>""".encode()
    files["ppt/_rels/presentation.xml.rels"] = rels(presentation_rels).encode()
    files["ppt/slideMasters/slideMaster1.xml"] = MASTER.encode()
    files["ppt/slideMasters/_rels/slideMaster1.xml.rels"] = rels([
        ("rIdTheme", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme", "../theme/theme1.xml"),
        ("rIdLayout", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml"),
    ]).encode()
    files["ppt/slideLayouts/slideLayout1.xml"] = LAYOUT.encode()
    files["ppt/slideLayouts/_rels/slideLayout1.xml.rels"] = rels([
        ("rIdMaster", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster", "../slideMasters/slideMaster1.xml"),
    ]).encode()
    files["ppt/theme/theme1.xml"] = THEME.encode()
    files["[Content_Types].xml"] = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Default Extension="jpg" ContentType="image/jpeg"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
  {slides}
</Types>""".format(slides="".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, len(slides) + 1)
    )).encode()
    files["_rels/.rels"] = rels([
        ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument", "ppt/presentation.xml"),
    ]).encode()

    for name, blob in files.items():
        if name.endswith(".xml") or name.endswith(".rels"):
            ET.fromstring(blob)

    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, blob in files.items():
            archive.writestr(name, blob)
    print(OUT, "slides", len(slides), "bytes", OUT.stat().st_size)


if __name__ == "__main__":
    main()
