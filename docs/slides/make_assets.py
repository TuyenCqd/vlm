#!/usr/bin/env python3
"""Frames with gate overlays and charts for the briefing slides."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-vision-guard")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font_manager.fontManager.addfont(FONT)
font_manager.fontManager.addfont(FONTB)
plt.rcParams["font.family"] = "DejaVu Sans"

OUT = Path(__file__).resolve().parent
FRAMES = Path("/tmp/vg-frames")
NAVY = (27, 58, 75, 220)
TEAL = (31, 111, 139, 90)
AMBER = (196, 148, 42, 110)
RED = (155, 44, 44, 230)
GREEN = (27, 122, 58, 230)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONTB if bold else FONT, size)


def _tag(draw: ImageDraw.ImageDraw, xy, text, fill, size=32):
    font = _font(size, True)
    x, y = xy
    w, h = draw.textsize(text, font=font)
    draw.rectangle((x, y, x + w + 22, y + h + 14), fill=fill)
    draw.text((x + 11, y + 5), text, font=font, fill=(255, 255, 255, 255))


def _arrow(draw, start, end, color, width=10):
    draw.line([start, end], fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = 28
    left = (x2 - ux * tip + px * tip * 0.55, y2 - uy * tip + py * tip * 0.55)
    right = (x2 - ux * tip - px * tip * 0.55, y2 - uy * tip - py * tip * 0.55)
    draw.polygon([end, left, right], fill=color)


def _base(name: str) -> Image.Image:
    return Image.open(FRAMES / name).convert("RGBA")


def scene_layout():
    im = _base("cctv_3.jpg")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.polygon([(180, 900), (1740, 900), (1860, 1070), (60, 1070)], fill=(27, 58, 75, 120))
    _tag(d, (70, 930), "Sảnh ngoài", NAVY, 34)
    d.rectangle((690, 470, 900, 820), outline=(31, 111, 139, 255), width=8)
    d.rectangle((690, 470, 900, 820), fill=(31, 111, 139, 55))
    _tag(d, (700, 430), "left_gap", (31, 111, 139, 230), 30)
    d.rectangle((1040, 470, 1260, 820), outline=(138, 106, 18, 255), width=8)
    d.rectangle((1040, 470, 1260, 820), fill=(196, 148, 42, 50))
    _tag(d, (1050, 430), "right_gap", (138, 106, 18, 230), 30)
    _arrow(d, (960, 860), (960, 360), (27, 122, 58, 255), 12)
    _tag(d, (990, 360), "Vào văn phòng", GREEN, 30)
    out = Image.alpha_composite(im, ov).convert("RGB")
    out.save(OUT / "scene-layout.jpg", quality=90)


def phantom_frame():
    im = _base("pp_2.jpg")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    _arrow(d, (860, 1020), (900, 520), (27, 122, 58, 255), 14)
    _tag(d, (930, 500), "Tới đầu đọc, lưng quay camera", GREEN, 28)
    _arrow(d, (980, 620), (1320, 1040), (155, 44, 44, 255), 12)
    _tag(d, (1080, 980), "Quay lại, không qua khe", RED, 28)
    _tag(d, (40, 40), "Clip dựng  ·  phantom_punching_v12", NAVY, 30)
    out = Image.alpha_composite(im, ov).convert("RGB")
    out.save(OUT / "phantom-overlay.jpg", quality=90)


def tailgate_frame():
    im = _base("tg3_3.jpg")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle((620, 430, 1080, 900), outline=(155, 44, 44, 255), width=8)
    d.rectangle((620, 430, 1080, 900), fill=(155, 44, 44, 40))
    _tag(d, (640, 390), "Cùng một khe, cùng chiều", RED, 30)
    _tag(d, (40, 40), "Clip dựng  ·  tail_gating_v3", NAVY, 30)
    out = Image.alpha_composite(im, ov).convert("RGB")
    out.save(OUT / "tailgate-overlay.jpg", quality=90)


def chart_versions():
    pos = [5, 1, 6, 19, 32, 35, 9, 30, 29, 30, 33]
    neg = [95, 96, 100, 95, 78, 51, 93, 93, 97, 95, 97]
    labels = [f"v{i}" for i in range(1, 12)]
    x = list(range(11))
    fig, ax = plt.subplots(figsize=(11.2, 5.4), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    width = 0.38
    ax.bar([i - width / 2 for i in x], [p / 36 * 100 for p in pos], width, color="#1F6F8B", label="Positive, trên 36 clip")
    ax.bar([i + width / 2 for i in x], neg, width, color="#C4A35A", label="Negative, trên 100 clip")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Phần trăm đúng", fontsize=12)
    ax.axhline(100, color="#E5E7EB", lw=1)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=11)
    ax.annotate("v6: nhớ vi phạm,\nnegative còn 51%", xy=(5, 51), xytext=(6.3, 28), fontsize=11, color="#9B2C2C", arrowprops={"arrowstyle": "->", "color": "#9B2C2C"})
    ax.annotate("v11 cao nhất\n130/136", xy=(10, 97), xytext=(8.15, 78), fontsize=11, color="#1B3A4B", arrowprops={"arrowstyle": "->", "color": "#1B3A4B"})
    fig.tight_layout()
    fig.savefig(OUT / "chart-versions.png", dpi=160)
    plt.close(fig)


def chart_false():
    labels = ["Văn bản", "Vote top-5", "Lớp vector"]
    day11 = [72, 33, 0]
    day12 = [84, 44, 0]
    x = list(range(3))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    b1 = ax.bar([i - width / 2 for i in x], day11, width, color="#1F6F8B", label="Ngày 11/11, 1.876 clip")
    b2 = ax.bar([i + width / 2 for i in x], day12, width, color="#C4A35A", label="Ngày 12/11, 1.595 clip")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylabel("Số clip bị báo nhầm", fontsize=12)
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2, str(int(h)), ha="center", va="bottom", fontsize=12, color="#1F2933")
    fig.tight_layout()
    fig.savefig(OUT / "chart-false-alarms.png", dpi=160)
    plt.close(fig)


def chart_tail():
    labels = ["Ngày 11/11", "Ngày 12/11"]
    text = [27, 22]
    head = [0, 0]
    x = list(range(2))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    b1 = ax.bar([i - width / 2 for i in x], text, width, color="#9B2C2C", label="Văn bản")
    b2 = ax.bar([i + width / 2 for i in x], head, width, color="#1B7A3A", label="Lớp vector")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylabel("Số clip bị báo nhầm", fontsize=12)
    ax.set_ylim(0, 40)
    ax.legend(frameon=False, fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, str(int(h)), ha="center", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "chart-tailgate.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    scene_layout()
    phantom_frame()
    tailgate_frame()
    chart_versions()
    chart_false()
    chart_tail()
    print("ok", OUT)
