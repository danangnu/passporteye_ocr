# services/ocr_service.py
import io
import re
import os
import shutil
import pathlib
import tempfile
from typing import Optional, Dict, Any

import numpy as np
from PIL import Image
import cv2
import pytesseract

# -------------------------------------------------------------------
# Robust Tesseract & TEMP setup (prevents WinError 5: Access is denied)
# -------------------------------------------------------------------
def _configure_tesseract_and_temp():
    # 1) Resolve tesseract executable
    candidates = []
    env_cmd = os.getenv("TESSERACT_CMD")
    if env_cmd:
        candidates.append(env_cmd)
    candidates += [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        shutil.which("tesseract") or "",
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            pytesseract.pytesseract.tesseract_cmd = c
            break

    # 2) Ensure TEMP/TMP are writable (services often cannot write default %TEMP%)
    # Override with TESS_TMP env or default to C:\tess_tmp
    tess_tmp = os.getenv("TESS_TMP", r"C:\tess_tmp")
    try:
        p = pathlib.Path(tess_tmp)
        p.mkdir(parents=True, exist_ok=True)
        # verify write access
        (p / "._writetest").write_text("ok", encoding="utf-8")
        os.environ["TMP"] = str(p)
        os.environ["TEMP"] = str(p)
        # also make Python's tempfile module pick it up for this process
        tempfile.tempdir = str(p)
    except Exception:
        # If we can't create/use custom temp, we keep defaults.
        pass

    # 3) Set TESSDATA_PREFIX if missing (helps some Windows installs)
    if not os.getenv("TESSDATA_PREFIX", ""):
        cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
        if cmd:
            td = os.path.join(os.path.dirname(cmd), "tessdata")
            if os.path.isdir(td):
                os.environ["TESSDATA_PREFIX"] = td

_configure_tesseract_and_temp()

# ---------------- image helpers ----------------
def pil_from_bytes(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("RGB")

def to_bgr_np(pil: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def read_image_file(bytes_img: bytes) -> np.ndarray:
    pil = pil_from_bytes(bytes_img)
    return to_bgr_np(pil)

def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[s.argmin()]    # tl
    rect[2] = pts[s.argmax()]    # br
    diff = np.diff(pts, axis=1)
    rect[1] = pts[diff.argmin()] # tr
    rect[3] = pts[diff.argmax()] # bl
    return rect

def detect_document_and_warp(bgr: np.ndarray) -> np.ndarray:
    """Find a 4-point document contour and warp. Return original if not found."""
    orig = bgr.copy()
    h, w = orig.shape[:2]
    small_factor = 800.0 / max(h, w) if max(h, w) > 1000 else 1.0
    process_gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    if small_factor != 1.0:
        process_gray = cv2.resize(process_gray, (int(w*small_factor), int(h*small_factor)))

    blur = cv2.GaussianBlur(process_gray, (5, 5), 0)
    edged = cv2.Canny(blur, 50, 200)
    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    doc_cnt = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_cnt = approx
            break

    if doc_cnt is None:
        return orig

    if small_factor != 1.0:
        doc_cnt = (doc_cnt / small_factor).astype("float32")
    else:
        doc_cnt = doc_cnt.astype("float32")

    pts = doc_cnt.reshape(4, 2)
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(orig, M, (maxWidth, maxHeight))
    return warped

def preprocess_for_tesseract(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if max(h, w) < 1000:
        scale = 1000.0 / max(h, w)
        gray = cv2.resize(gray, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_LINEAR)
    gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 12)
    gray = cv2.medianBlur(gray, 3)
    return gray

def image_to_text(bgr: np.ndarray) -> str:
    gray = preprocess_for_tesseract(bgr)
    # Stable LSTM engine + "assume a block of text"
    cfg = "--oem 1 --psm 6"
    text = pytesseract.image_to_string(gray, lang="eng", config=cfg)
    return text

# ---------------- heuristics/parsers ----------------
PASSPORT_NUMBER_RE = re.compile(r'\b([A-Z][0-9]{7,8})\b')
DL_LABEL_RE = re.compile(r'\b(DL|DL NO|DRIVING LICEN[SC]E NO|DRIVING LICENCE NO)[:\s\-]*([A-Z0-9\-/ ]{5,25})', re.IGNORECASE)
GENERIC_ALNUM_RE = re.compile(r'\b([A-Z0-9]{8,20})\b')

DATE_PATTERNS = [
    re.compile(r'(\d{2}[\/\-\.\s]\d{2}[\/\-\.\s]\d{4})'),  # dd-mm-yyyy
    re.compile(r'(\d{4}[\/\-\.\s]\d{2}[\/\-\.\s]\d{2})'),  # yyyy-mm-dd
    re.compile(r'(\d{2}[\/\-\.\s]\d{4})'),                # mm-yyyy
]

def find_date(text: str) -> Optional[str]:
    for p in DATE_PATTERNS:
        m = p.search(text)
        if m:
            return m.group(1)
    m = re.search(r'(19|20)\d{2}', text)
    return m.group(0) if m else None

def find_name(text: str) -> Optional[str]:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for ln in lines:
        up = ln.upper()
        if up.startswith("NAME") or "S/O" in up or "D/O" in up or "SON OF" in up:
            cleaned = re.sub(r'(?i)^(NAME[:\-\s]*)', '', ln).strip()
            return cleaned
    for ln in lines:
        parts = ln.split()
        if 2 <= len(parts) <= 4 and all(any(c.isalpha() for c in p) for p in parts):
            return ln
    return None

def extract_passport_info(text: str) -> Optional[Dict[str, Any]]:
    up = text.upper()
    lines = [ln.strip() for ln in up.splitlines() if ln.strip()]
    info: Dict[str, Any] = {}
    mrz_lines = [ln for ln in lines if '<' in ln and len(ln) >= 30]
    if mrz_lines:
        info['mrz'] = "\n".join(mrz_lines[-2:])
        m = PASSPORT_NUMBER_RE.search(up)
        if m:
            info['passport_number'] = m.group(1)
    else:
        m = PASSPORT_NUMBER_RE.search(up)
        if m:
            info['passport_number'] = m.group(1)
    dob = find_date(up)
    if dob:
        info['date_of_birth'] = dob
    name = find_name(text)
    if name:
        info['name'] = name
    return info or None

def extract_driver_license_info(text: str) -> Optional[Dict[str, Any]]:
    up = text.upper()
    info: Dict[str, Any] = {}
    m = DL_LABEL_RE.search(text)
    if m:
        candidate = m.group(2).strip()
        candidate = re.sub(r'[^A-Z0-9]', '', candidate.upper())
        info['dl_number'] = candidate
    else:
        m2 = GENERIC_ALNUM_RE.search(up)
        if m2:
            info['dl_number'] = m2.group(1)
    dob = find_date(up)
    if dob:
        info['date_of_birth'] = dob
    name = find_name(text)
    if name:
        info['name'] = name
    return info or None

# ---------------- public service entrypoint ----------------
def process_image_bytes(img_bytes: bytes) -> Dict[str, Any]:
    """
    Returns:
    {
      "raw_text": "...",
      "passport": {...} or None,
      "driver_license": {...} or None
    }
    """
    try:
        bgr = read_image_file(img_bytes)
    except Exception as e:
        raise ValueError(f"Cannot read image bytes: {e}")

    try:
        warped = detect_document_and_warp(bgr)
    except Exception:
        warped = bgr

    try:
        raw_text = image_to_text(warped)
    except PermissionError as e:
        # Typical on Windows when Tesseract cannot execute or write TEMP
        raise RuntimeError(
            "Tesseract OCR failed due to permission issue. "
            "Check TESSERACT_CMD path, allow-list python.exe/tesseract.exe in Defender, "
            "and ensure TEMP/TMP are writable."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Tesseract OCR failed: {e}")

    passport = extract_passport_info(raw_text)
    driver_license = extract_driver_license_info(raw_text)

    return {
        "raw_text": raw_text,
        "passport": passport,
        "driver_license": driver_license,
    }
