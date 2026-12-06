"""End-to-end verification tests for GateShield AI (Crestwood + Universal Any-ID + Custom Enrollment)."""

import io
import json
import shutil
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import qrcode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.detector.template_check import CUSTOM_DIR
from backend.main import app
from scripts.generate_samples import _generate_portrait, _load_font

client = TestClient(app)


def _make_external_card(
    tamper_photo: bool = False,
    add_photoshop_exif: bool = False,
    header_rgb: tuple[int, int, int] = (14, 108, 94),
) -> bytes:
    """Create a completely different external ID layout (photo on RIGHT, green theme, QR on bottom-left)."""
    w, h = 856, 540
    card = Image.new("RGB", (w, h), (242, 248, 246))
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, w, 96), fill=header_rgb)
    draw.text((34, 24), "METRO TECH SUMMIT 2026", fill=(255, 255, 255), font=_load_font(28, bold=True))
    draw.text((34, 60), "DELEGATE ACCESS PASS", fill=(180, 245, 230), font=_load_font(15, bold=True))

    # Portrait on the RIGHT side (different from Crestwood's left side!)
    portrait = _generate_portrait(
        skin=(208, 162, 130),
        hair=(30, 24, 24),
        shirt=(22, 92, 82),
        seed=888,
    )
    draw.rectangle((596, 126, 814, 384), outline=header_rgb, width=3)
    card.paste(portrait.resize((212, 252)), (599, 129))

    # Text fields on the LEFT
    f_lbl = _load_font(13, bold=True)
    f_val = _load_font(22, bold=True)
    draw.text((34, 130), "FULL NAME", fill=(90, 110, 105), font=f_lbl)
    draw.text((34, 148), "SNEHA KAPOOR", fill=(16, 28, 26), font=f_val)
    draw.text((34, 198), "ID NUMBER", fill=(90, 110, 105), font=f_lbl)
    draw.text((34, 216), "MTS-8842", fill=(16, 28, 26), font=f_val)
    draw.text((34, 266), "VALID UNTIL", fill=(90, 110, 105), font=f_lbl)
    draw.text((34, 284), "2027-03-31", fill=(16, 28, 26), font=f_val)

    # QR on bottom-left
    qr = qrcode.QRCode(version=2, box_size=4, border=2)
    qr.add_data(json.dumps({"id": "MTS-8842", "name": "SNEHA KAPOOR", "exp": "2027-03-31"}))
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color=(16, 28, 26), back_color=(255, 255, 255)).convert("RGB").resize((138, 138))
    card.paste(qr_img, (34, 355))

    if tamper_photo:
        base_buf = io.BytesIO()
        card.save(base_buf, format="JPEG", quality=68)
        base_buf.seek(0)
        card = Image.open(base_buf).convert("RGB")

        alt_face = _generate_portrait(
            skin=(238, 195, 170),
            hair=(165, 85, 35),
            shirt=(170, 40, 40),
            bg_top=(248, 232, 214),
            bg_bot=(230, 206, 182),
            seed=999,
        )
        face_buf = io.BytesIO()
        alt_face.save(face_buf, format="JPEG", quality=99)
        face_buf.seek(0)
        spliced = Image.open(face_buf).convert("RGB").resize((204, 244), Image.Resampling.NEAREST)
        card.paste(spliced, (603, 133))

    out = io.BytesIO()
    if add_photoshop_exif:
        exif = card.getexif()
        exif[0x0131] = "Adobe Photoshop 25.0 (Windows)"
        card.save(out, format="JPEG", quality=95, exif=exif)
    else:
        card.save(out, format="JPEG", quality=94)
    return out.getvalue()


def test_health_and_samples() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    s = client.get("/api/samples")
    assert s.status_code == 200
    assert len(s.json()) == 7


def test_frontend_served() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "GateShield AI" in r.text
    assert "Enroll Reference ID" in r.text


def test_expected_sample_verdicts() -> None:
    expected = {
        "01_genuine_arjun.jpg": "GENUINE",
        "02_genuine_angled_scan.jpg": "GENUINE",
        "03_suspicious_blurry_glare.jpg": "SUSPICIOUS",
        "04_suspicious_expired_card.jpg": "SUSPICIOUS",
        "05_fake_photo_swap.jpg": "FAKE",
        "06_fake_text_tamper.jpg": "FAKE",
        "07_fake_forged_template.jpg": "FAKE",
    }
    for filename, verdict in expected.items():
        r = client.post(f"/api/analyze-sample/{filename}")
        assert r.status_code == 200, f"Failed on {filename}: {r.text}"
        data = r.json()
        assert data["verdict"] == verdict, f"{filename}: got {data['verdict']} ({data['summary']})"
        assert data["metrics"]["verification_mode"] == "crestwood"


def test_universal_arbitrary_uploaded_ids() -> None:
    # 1. Genuine external ID (totally different layout) -> Universal mode -> GENUINE
    genuine_ext = _make_external_card()
    r1 = client.post("/api/analyze", files={"file": ("metro_genuine.jpg", genuine_ext, "image/jpeg")}, data={"mode": "auto"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["metrics"]["verification_mode"] == "universal"
    assert d1["verdict"] == "GENUINE", f"Expected GENUINE for external ID, got {d1['verdict']}: {d1['findings']}"

    # 2. Tampered external ID (right-side photo swap) -> Universal mode -> FAKE
    tampered_ext = _make_external_card(tamper_photo=True)
    r2 = client.post("/api/analyze", files={"file": ("metro_swap.jpg", tampered_ext, "image/jpeg")}, data={"mode": "auto"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["verdict"] == "FAKE", f"Expected FAKE for tampered external ID, got {d2['verdict']}: {d2['findings']}"

    # 3. Metadata Photoshop trace -> FAKE
    ps_ext = _make_external_card(add_photoshop_exif=True)
    r3 = client.post("/api/analyze", files={"file": ("metro_ps.jpg", ps_ext, "image/jpeg")}, data={"mode": "auto"})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["verdict"] == "FAKE"
    assert d3["metrics"]["metadata_software"] == "Photoshop"


def test_custom_template_enrollment() -> None:
    backup_exists = CUSTOM_DIR.exists()
    try:
        genuine_ext = _make_external_card()
        enr = client.post(
            "/api/templates/enroll",
            files={"file": ("metro_ref.jpg", genuine_ext, "image/jpeg")},
            data={"name": "Metro Tech Pass"},
        )
        assert enr.status_code == 200
        tid = enr.json()["template"]["id"]

        # Matching card in auto mode should now match custom template!
        r_ok = client.post("/api/analyze", files={"file": ("metro_check.jpg", genuine_ext, "image/jpeg")}, data={"mode": "auto"})
        assert r_ok.status_code == 200
        assert r_ok.json()["metrics"]["verification_mode"] == f"custom:{tid}"
        assert r_ok.json()["verdict"] == "GENUINE"

        # Wrong-colored counterfeit checked against enrolled template -> FAKE
        forged_color = _make_external_card(header_rgb=(140, 24, 36))
        r_bad = client.post("/api/analyze", files={"file": ("metro_bad.jpg", forged_color, "image/jpeg")}, data={"mode": tid})
        assert r_bad.status_code == 200
        assert r_bad.json()["verdict"] == "FAKE"
    finally:
        if not backup_exists and CUSTOM_DIR.exists():
            shutil.rmtree(CUSTOM_DIR)


def test_batch_scan() -> None:
    b = client.post("/api/batch-scan")
    assert b.status_code == 200
    bdata = b.json()
    assert bdata["total_scanned"] == 7
    assert bdata["counts"] == {"GENUINE": 2, "SUSPICIOUS": 2, "FAKE": 3}


if __name__ == "__main__":
    test_health_and_samples()
    test_frontend_served()
    test_expected_sample_verdicts()
    test_universal_arbitrary_uploaded_ids()
    test_custom_template_enrollment()
    test_batch_scan()
    print("ALL END-TO-END TESTS PASSED (CRESTWOOD + UNIVERSAL + CUSTOM ENROLLMENT)!")
