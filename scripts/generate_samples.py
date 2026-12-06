"""Generate realistic sample Campus ID cards, reference template assets, and mock registry."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
DATA_DIR = ROOT / "data"

CARD_W = 856
CARD_H = 540


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/calibri.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_crest(draw: ImageDraw.ImageDraw, cx: int, cy: int, radius: int, accent: tuple[int, int, int]) -> None:
    # Outer shield/seal ring
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(255, 255, 255), outline=accent, width=4)
    inner = radius - 7
    draw.ellipse((cx - inner, cy - inner, cx + inner, cy + inner), fill=(18, 44, 86), outline=(235, 190, 72), width=2)
    # Stylized torch/book crest geometry
    draw.polygon(
        [
            (cx, cy - 18),
            (cx + 15, cy - 6),
            (cx + 11, cy + 16),
            (cx, cy + 22),
            (cx - 11, cy + 16),
            (cx - 15, cy - 6),
        ],
        fill=accent,
        outline=(255, 255, 255),
    )
    draw.line([(cx, cy - 12), (cx, cy + 16)], fill=(18, 44, 86), width=3)
    draw.line([(cx - 10, cy + 2), (cx + 10, cy + 2)], fill=(18, 44, 86), width=3)


def _generate_portrait(
    w: int = 210,
    h: int = 250,
    skin: tuple[int, int, int] = (212, 165, 132),
    hair: tuple[int, int, int] = (32, 26, 24),
    shirt: tuple[int, int, int] = (36, 78, 138),
    bg_top: tuple[int, int, int] = (224, 234, 246),
    bg_bot: tuple[int, int, int] = (192, 210, 230),
    glasses: bool = False,
    seed: int = 42,
) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for y in range(h):
        t = y / max(h - 1, 1)
        arr[y, :, 0] = bg_top[0] * (1 - t) + bg_bot[0] * t
        arr[y, :, 1] = bg_top[1] * (1 - t) + bg_bot[1] * t
        arr[y, :, 2] = bg_top[2] * (1 - t) + bg_bot[2] * t

    img = Image.fromarray(arr.astype(np.uint8))
    draw = ImageDraw.Draw(img)

    cx = w // 2
    # Shoulders / shirt
    draw.pieslice((cx - 95, h - 90, cx + 95, h + 95), start=180, end=360, fill=shirt)
    # Collar V
    draw.polygon([(cx - 24, h - 75), (cx + 24, h - 75), (cx, h - 38)], fill=(242, 244, 248))
    # Neck
    neck = tuple(max(0, c - 22) for c in skin)
    draw.rectangle((cx - 19, 145, cx + 19, 192), fill=neck)

    # Hair back
    draw.ellipse((cx - 56, 32, cx + 56, 138), fill=hair)
    # Ears
    draw.ellipse((cx - 54, 92, cx - 38, 122), fill=neck)
    draw.ellipse((cx + 38, 92, cx + 54, 122), fill=neck)

    # Head / face with soft shading
    draw.ellipse((cx - 46, 46, cx + 46, 160), fill=skin)
    # Hair top bangs
    draw.pieslice((cx - 50, 32, cx + 50, 108), start=180, end=360, fill=hair)

    # Eyes & eyebrows
    for side in (-1, 1):
        ex = cx + side * 18
        draw.arc((ex - 10, 84, ex + 10, 94), start=190, end=350, fill=hair, width=3)
        draw.ellipse((ex - 7, 94, ex + 7, 104), fill=(250, 250, 250))
        draw.ellipse((ex - 4, 95, ex + 4, 103), fill=(44, 34, 28))
        draw.ellipse((ex - 1, 97, ex + 2, 100), fill=(255, 255, 255))

    if glasses:
        draw.rectangle((cx - 32, 90, cx - 5, 109), outline=(40, 44, 52), width=2)
        draw.rectangle((cx + 5, 90, cx + 32, 109), outline=(40, 44, 52), width=2)
        draw.line([(cx - 5, 98), (cx + 5, 98)], fill=(40, 44, 52), width=2)

    # Nose & smile
    draw.line([(cx, 98), (cx - 3, 122), (cx + 4, 124)], fill=tuple(max(0, c - 36) for c in skin), width=2)
    draw.arc((cx - 16, 126, cx + 16, 144), start=15, end=165, fill=(145, 72, 74), width=3)

    # Subtle blur + camera sensor grain for natural photo texture
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    np_img = np.array(img, dtype=np.float32)
    noise = rng.normal(0, 2.2, size=np_img.shape)
    np_img = np.clip(np_img + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(np_img)


def _create_base_card_background(
    header_color: tuple[int, int, int] = (15, 42, 84),
    accent_color: tuple[int, int, int] = (218, 168, 46),
    university_title: str = "CRESTWOOD INSTITUTE OF TECHNOLOGY",
    subtitle: str = "OFFICIAL CAMPUS IDENTITY CARD",
    seed: int = 10,
) -> Image.Image:
    rng = np.random.default_rng(seed)
    # Soft off-white textured card stock
    base = np.full((CARD_H, CARD_W, 3), (244, 247, 252), dtype=np.float32)

    # Subtle diagonal guilloche wave lines across body for authentic texture
    yy, xx = np.mgrid[0:CARD_H, 0:CARD_W]
    wave = np.sin((xx * 0.045) + np.sin(yy * 0.03) * 2.2) * 3.5
    base[:, :, 0] -= np.clip(wave, 0, 5)
    base[:, :, 1] -= np.clip(wave * 0.7, 0, 4)
    base += rng.normal(0, 1.3, size=base.shape)
    base = np.clip(base, 0, 255).astype(np.uint8)

    card = Image.fromarray(base)
    draw = ImageDraw.Draw(card)

    # Header banner
    draw.rectangle((0, 0, CARD_W, 108), fill=header_color)
    draw.rectangle((0, 108, CARD_W, 116), fill=accent_color)

    # Crest
    _draw_crest(draw, cx=64, cy=54, radius=36, accent=accent_color)

    # Header Text
    f_title = _load_font(26, bold=True)
    f_sub = _load_font(15, bold=True)
    draw.text((118, 24), university_title, fill=(255, 255, 255), font=f_title)
    draw.text((118, 62), subtitle, fill=accent_color, font=f_sub)

    # Hologram / security seal box on top-right
    draw.rounded_rectangle((742, 20, 830, 88), radius=10, fill=(28, 68, 128), outline=accent_color, width=2)
    f_holo = _load_font(11, bold=True)
    draw.text((755, 36), "CIT-SEC", fill=(210, 232, 255), font=f_holo)
    draw.text((760, 54), "2026", fill=accent_color, font=f_holo)

    # Bottom footer strip
    draw.rectangle((0, CARD_H - 36, CARD_W, CARD_H), fill=header_color)
    f_foot = _load_font(13, bold=False)
    draw.text(
        (28, CARD_H - 27),
        "PROPERTY OF CRESTWOOD INSTITUTE  |  GATE & EXAM VERIFICATION REQUIRED",
        fill=(220, 230, 245),
        font=f_foot,
    )

    return card


def _make_qr(payload: str, size: int = 148) -> Image.Image:
    qr = qrcode.QRCode(version=2, error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=5, border=2)
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color=(15, 30, 58), back_color=(255, 255, 255)).convert("RGB")
    return img.resize((size, size), Image.Resampling.NEAREST)


def build_campus_card(
    name: str,
    card_id: str,
    department: str,
    role: str,
    issue_date: str,
    expiry_date: str,
    portrait: Image.Image,
    qr_payload: str | None = None,
    header_color: tuple[int, int, int] = (15, 42, 84),
    accent_color: tuple[int, int, int] = (218, 168, 46),
    university_title: str = "CRESTWOOD INSTITUTE OF TECHNOLOGY",
    subtitle: str = "OFFICIAL CAMPUS IDENTITY CARD",
    seed: int = 10,
) -> Image.Image:
    card = _create_base_card_background(
        header_color=header_color,
        accent_color=accent_color,
        university_title=university_title,
        subtitle=subtitle,
        seed=seed,
    )
    draw = ImageDraw.Draw(card)

    # Photo frame + portrait at fixed template coordinates (36, 144, 246, 394)
    px, py, pw, ph = 36, 144, 210, 250
    draw.rectangle((px - 3, py - 3, px + pw + 3, py + ph + 3), outline=header_color, width=3)
    card.paste(portrait.resize((pw, ph), Image.Resampling.BICUBIC), (px, py))

    # Role pill under portrait
    draw.rounded_rectangle((36, 408, 246, 444), radius=6, fill=header_color)
    f_role = _load_font(17, bold=True)
    draw.text((88, 417), role.upper(), fill=(255, 255, 255), font=f_role)

    # Text fields
    f_label = _load_font(13, bold=True)
    f_val = _load_font(23, bold=True)
    f_val_sm = _load_font(19, bold=True)

    fields = [
        ("FULL NAME", name, 144, f_val),
        ("ID NUMBER", card_id, 208, f_val),
        ("DEPARTMENT", department, 272, f_val_sm),
        ("ISSUED", issue_date, 336, f_val_sm),
        ("EXPIRES", expiry_date, 400, f_val_sm),
    ]
    for label, value, y, font in fields:
        if label in ("ISSUED", "EXPIRES"):
            x = 276 if label == "ISSUED" else 460
            y_pos = 344
            draw.text((x, y_pos), label, fill=(95, 110, 134), font=f_label)
            draw.text((x, y_pos + 18), value, fill=(18, 28, 48), font=font)
        else:
            draw.text((276, y), label, fill=(95, 110, 134), font=f_label)
            draw.text((276, y + 18), value, fill=(18, 28, 48), font=font)

    # Signature line
    draw.line([(276, 456), (485, 456)], fill=(140, 152, 172), width=2)
    draw.text((276, 462), "REGISTRAR AUTHORIZED SIGNATURE", fill=(105, 118, 140), font=_load_font(11, bold=True))

    # QR block on right (662, 148)
    if qr_payload:
        qr_img = _make_qr(qr_payload, size=154)
        draw.rectangle((658, 144, 820, 306), fill=(255, 255, 255), outline=(190, 202, 222), width=2)
        card.paste(qr_img, (662, 148))
        draw.text((666, 314), "SCAN TO VERIFY", fill=(75, 92, 118), font=_load_font(12, bold=True))

    return card


def _place_on_desk_with_perspective(card: Image.Image, seed: int = 77) -> Image.Image:
    """Place a card onto a textured dark desk at a realistic slight tilt for scan-alignment testing."""
    rng = np.random.default_rng(seed)
    bg_w, bg_h = 1120, 740
    desk = np.full((bg_h, bg_w, 3), (48, 54, 64), dtype=np.float32)
    desk += rng.normal(0, 4.0, size=desk.shape)
    desk = np.clip(desk, 0, 255).astype(np.uint8)

    card_bgr = cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR)
    src = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
    dst = np.float32([[132, 92], [1002, 118], [976, 650], [108, 622]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card_bgr, M, (bg_w, bg_h), borderValue=(48, 54, 64))

    mask = np.zeros((CARD_H, CARD_W), dtype=np.uint8) + 255
    warped_mask = cv2.warpPerspective(mask, M, (bg_w, bg_h))
    desk_bgr = cv2.cvtColor(desk, cv2.COLOR_RGB2BGR)
    combined = np.where(warped_mask[:, :, None] > 128, warped, desk_bgr)
    return Image.fromarray(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save reference template banner (used by template checker)
    ref_bg = _create_base_card_background(seed=1)
    ref_bg.save(DATA_DIR / "reference_template.png")

    registry: dict[str, dict[str, Any]] = {
        "CIT-2024-0142": {
            "name": "ARJUN MEHTA",
            "department": "COMPUTER SCIENCE",
            "role": "STUDENT",
            "issue_date": "2024-08-01",
            "expiry_date": "2028-06-30",
            "status": "ACTIVE",
        },
        "CIT-2025-0389": {
            "name": "PRIYA NAIR",
            "department": "DATA SCIENCE & AI",
            "role": "STUDENT",
            "issue_date": "2025-08-01",
            "expiry_date": "2029-06-30",
            "status": "ACTIVE",
        },
        "CIT-2023-0711": {
            "name": "ROHAN VERMA",
            "department": "ELECTRONICS ENG.",
            "role": "STUDENT",
            "issue_date": "2023-08-01",
            "expiry_date": "2027-06-30",
            "status": "ACTIVE",
        },
        "CIT-2020-0094": {
            "name": "KABIR SHARMA",
            "department": "MECHANICAL ENG.",
            "role": "STUDENT",
            "issue_date": "2020-08-01",
            "expiry_date": "2024-05-31",
            "status": "EXPIRED",
        },
    }
    (DATA_DIR / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    # 1. Genuine clean scan
    p_arjun = _generate_portrait(
        skin=(198, 148, 114),
        hair=(24, 20, 20),
        shirt=(28, 72, 134),
        glasses=True,
        seed=101,
    )
    qr_arjun = json.dumps({"id": "CIT-2024-0142", "name": "ARJUN MEHTA", "exp": "2028-06-30"})
    card_arjun = build_campus_card(
        name="ARJUN MEHTA",
        card_id="CIT-2024-0142",
        department="COMPUTER SCIENCE",
        role="STUDENT",
        issue_date="2024-08-01",
        expiry_date="2028-06-30",
        portrait=p_arjun,
        qr_payload=qr_arjun,
        seed=11,
    )
    card_arjun.save(SAMPLES_DIR / "01_genuine_arjun.jpg", quality=92)

    # 2. Genuine slightly angled desk scan
    p_priya = _generate_portrait(
        skin=(206, 158, 126),
        hair=(32, 22, 18),
        shirt=(112, 42, 92),
        glasses=False,
        seed=202,
    )
    qr_priya = json.dumps({"id": "CIT-2025-0389", "name": "PRIYA NAIR", "exp": "2029-06-30"})
    card_priya = build_campus_card(
        name="PRIYA NAIR",
        card_id="CIT-2025-0389",
        department="DATA SCIENCE & AI",
        role="STUDENT",
        issue_date="2025-08-01",
        expiry_date="2029-06-30",
        portrait=p_priya,
        qr_payload=qr_priya,
        seed=22,
    )
    desk_priya = _place_on_desk_with_perspective(card_priya, seed=203)
    desk_priya.save(SAMPLES_DIR / "02_genuine_angled_scan.jpg", quality=92)

    # 3. Suspicious: Blurry + glare phone photo of genuine card
    p_rohan = _generate_portrait(
        skin=(188, 138, 106),
        hair=(20, 20, 24),
        shirt=(38, 96, 84),
        glasses=False,
        seed=303,
    )
    qr_rohan = json.dumps({"id": "CIT-2023-0711", "name": "ROHAN VERMA", "exp": "2027-06-30"})
    card_rohan = build_campus_card(
        name="ROHAN VERMA",
        card_id="CIT-2023-0711",
        department="ELECTRONICS ENG.",
        role="STUDENT",
        issue_date="2023-08-01",
        expiry_date="2027-06-30",
        portrait=p_rohan,
        qr_payload=qr_rohan,
        seed=33,
    )
    blurry = card_rohan.filter(ImageFilter.GaussianBlur(radius=3.2))
    # Add diagonal light glare streak across upper-middle
    blurry_np = np.array(blurry, dtype=np.float32)
    yy, xx = np.mgrid[0:CARD_H, 0:CARD_W]
    glare = np.exp(-(((xx - 430) * 0.55 + (yy - 210) * 0.85) ** 2) / (2 * 65**2)) * 92
    blurry_np = np.clip(blurry_np + glare[:, :, None], 0, 255).astype(np.uint8)
    Image.fromarray(blurry_np).save(SAMPLES_DIR / "03_suspicious_blurry_glare.jpg", quality=90)

    # 4. Suspicious: Authentic layout & QR match, but expired card
    p_kabir = _generate_portrait(
        skin=(214, 172, 140),
        hair=(40, 32, 28),
        shirt=(76, 68, 118),
        glasses=True,
        seed=404,
    )
    qr_kabir = json.dumps({"id": "CIT-2020-0094", "name": "KABIR SHARMA", "exp": "2024-05-31"})
    card_kabir = build_campus_card(
        name="KABIR SHARMA",
        card_id="CIT-2020-0094",
        department="MECHANICAL ENG.",
        role="STUDENT",
        issue_date="2020-08-01",
        expiry_date="2024-05-31",
        portrait=p_kabir,
        qr_payload=qr_kabir,
        seed=44,
    )
    card_kabir.save(SAMPLES_DIR / "04_suspicious_expired_card.jpg", quality=92)

    # 5. Fake: Photo Swap Attack (spliced portrait with mismatched JPEG history & hard paste border)
    orig_path = DATA_DIR / "_tmp_orig_swap.jpg"
    splice_path = DATA_DIR / "_tmp_splice_face.jpg"
    card_arjun.save(orig_path, quality=72)
    fake_face = _generate_portrait(
        skin=(236, 198, 175),
        hair=(150, 92, 42),
        shirt=(168, 42, 42),
        bg_top=(246, 232, 212),
        bg_bot=(232, 210, 184),
        glasses=False,
        seed=505,
    )
    fake_face.save(splice_path, quality=99)
    tampered_swap = Image.open(orig_path).convert("RGB")
    spliced_portrait = Image.open(splice_path).convert("RGB").resize((202, 242), Image.Resampling.NEAREST)
    # Paste slightly offset inside the frame leaving a visible splice edge & compression mismatch
    tampered_swap.paste(spliced_portrait, (40, 148))
    tampered_swap.save(SAMPLES_DIR / "05_fake_photo_swap.jpg", quality=98)

    # 6. Fake: Text Tampering Attack (edited ID & Expiry over original card -> ELA hotspot + QR mismatch)
    orig_text_path = DATA_DIR / "_tmp_orig_text.jpg"
    card_rohan.save(orig_text_path, quality=70)
    tampered_text = Image.open(orig_text_path).convert("RGB")
    tdraw = ImageDraw.Draw(tampered_text)
    # Paint white patch over ID number & expiry date and type forged values
    tdraw.rectangle((272, 224, 535, 256), fill=(246, 248, 252))
    tdraw.text((279, 225), "CIT-2026-9999", fill=(10, 18, 36), font=_load_font(23, bold=True))
    tdraw.rectangle((456, 360, 625, 392), fill=(246, 248, 252))
    tdraw.text((462, 361), "2030-12-31", fill=(10, 18, 36), font=_load_font(19, bold=True))
    tampered_text.save(SAMPLES_DIR / "06_fake_text_tamper.jpg", quality=98)

    # 7. Fake: Forged Template / Unknown Colors & Bogus QR
    p_forged = _generate_portrait(
        skin=(210, 162, 130),
        hair=(28, 28, 34),
        shirt=(130, 32, 32),
        seed=707,
    )
    card_forged = build_campus_card(
        name="ALEX MERCER",
        card_id="FAKE-0001-XX",
        department="VISITOR ACCESS",
        role="VIP",
        issue_date="2026-12-01",
        expiry_date="2035-01-01",
        portrait=p_forged,
        qr_payload="https://unverified-badge.example/FAKE-0001",
        header_color=(128, 22, 32),
        accent_color=(230, 120, 40),
        university_title="CRESTWOOD UNIVERZITY CAMPUS",
        subtitle="TEMP PASS",
        seed=77,
    )
    card_forged.save(SAMPLES_DIR / "07_fake_forged_template.jpg", quality=92)

    for tmp in (orig_path, splice_path, orig_text_path):
        if tmp.exists():
            tmp.unlink()

    print(f"Generated {len(list(SAMPLES_DIR.glob('*.jpg')))} sample IDs in {SAMPLES_DIR}")


if __name__ == "__main__":
    main()

