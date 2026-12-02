"""
UCS420 - Cognitive Computing | Lab Assignment 9
Task 1: Cognitive Assistant for Reading Medicine Bottle Labels
Name: Sahil Sharma | Roll No: 1024170333

Pipeline:
  Image -> (optional LandingLens label detection / crop) -> preprocessing
        -> OCR (EasyOCR) -> field extraction (regex) -> spoken/text summary

Install:
  pip install easyocr opencv-python pyttsx3 numpy landingai
Usage:
  python task1_medicine_label_reader.py --image bottle.jpg
  python task1_medicine_label_reader.py --image bottle.jpg --speak
  (optional) --landing_key KEY --landing_endpoint ENDPOINT_ID  -> crop label via LandingLens
"""
import argparse
import re
import cv2
import numpy as np
import easyocr


# ---------- 1. Optional: LandingLens label detection ----------
def crop_with_landinglens(image_path, api_key, endpoint_id):
    """Run the deployed LandingLens object-detection model (official `landingai` library),
    take the union of all detected text regions (+ padding) and return that crop.
    Falls back to the full image if anything fails."""
    img = cv2.imread(image_path)
    try:
        from PIL import Image
        from landingai.predict import Predictor

        predictor = Predictor(endpoint_id, api_key=api_key)
        preds = predictor.predict(Image.open(image_path).convert("RGB"))
        boxes = [p.bboxes for p in preds if p.score >= 0.3]   # (xmin, ymin, xmax, ymax)
        if not boxes:
            print("[warn] no confident detections; using full image")
            return img
        # This dataset labels every TEXT REGION on the label, so detections are many small boxes.
        h, w = img.shape[:2]
        pad = 15
        x1 = max(0, int(min(b[0] for b in boxes)) - pad)
        y1 = max(0, int(min(b[1] for b in boxes)) - pad)
        x2 = min(w, int(max(b[2] for b in boxes)) + pad)
        y2 = min(h, int(max(b[3] for b in boxes)) + pad)
        print(f"[LandingLens] {len(boxes)} text regions detected, label area: ({x1},{y1})-({x2},{y2})")
        crop = img[y1:y2, x1:x2]
        cv2.imwrite("detected_label_crop.jpg", crop)
        return crop
    except Exception as e:
        print(f"[warn] LandingLens crop failed ({e}); using full image")
        return img


# ---------- 2. Preprocessing ----------
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, h=15)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return gray


# ---------- 3. OCR ----------
def run_ocr(img):
    reader = easyocr.Reader(["en"], gpu=False)
    results = reader.readtext(img)
    lines = [(txt, conf) for _, txt, conf in results if conf > 0.3]
    return lines


# ---------- 4. Field extraction ----------
def extract_fields(lines):
    text = " | ".join(t for t, _ in lines)
    fields = {}

    m = re.search(r"(\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|iu))\b", text, re.I)
    fields["dosage/strength"] = m.group(1) if m else "Not found"

    m = re.search(r"(?:exp(?:iry)?\.?\s*(?:date)?[:\-\s]*)(\d{1,2}[/\-\.]\d{2,4}|[A-Za-z]{3,9}\.?\s?\d{2,4})", text, re.I)
    fields["expiry"] = m.group(1) if m else "Not found"

    m = re.search(r"(?:mfg|mfd|manufactur\w*)\.?\s*(?:date)?[:\-\s]*(\d{1,2}[/\-\.]\d{2,4}|[A-Za-z]{3,9}\.?\s?\d{2,4})", text, re.I)
    fields["manufacture"] = m.group(1) if m else "Not found"

    m = re.search(r"(?:batch|b\.?\s?no\.?|lot)\.?\s*[:\-]?\s*([A-Z0-9\-]{3,})", text, re.I)
    fields["batch"] = m.group(1) if m else "Not found"

    m = re.search(r"(?:mrp|price)[^\d]{0,10}([\d.,]+)", text, re.I)
    fields["price"] = m.group(1) if m else "Not found"

    # Medicine name heuristic: highest-confidence line with letters, usually the largest/first text
    skip = r"\bexp|\bmfg|\bmfd|manufactur|batch|b\.?\s?no|\bmrp|price|store|keep|reach of|schedule|warning|dosage|each|contains"
    name_candidates = [t for t, c in lines if re.search(r"[A-Za-z]{4,}", t)
                       and not re.search(skip, t, re.I)]
    fields["medicine name (guess)"] = name_candidates[0].strip() if name_candidates else "Not found"
    return fields


# ---------- 5. Cognitive layer: warnings + summary ----------
def build_advice(fields):
    advice = []
    if fields["expiry"] == "Not found":
        advice.append("Expiry date could not be read. Please check the bottle manually.")
    advice.append("Always follow your doctor's prescription. Keep medicines away from children.")
    return advice


def speak(text):
    import pyttsx3
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--speak", action="store_true")
    ap.add_argument("--landing_key")
    ap.add_argument("--landing_endpoint")
    args = ap.parse_args()

    img = crop_with_landinglens(args.image, args.landing_key, args.landing_endpoint) \
        if args.landing_key else cv2.imread(args.image)
    proc = preprocess(img)
    lines = run_ocr(proc)

    print("\n--- Raw OCR ---")
    for t, c in lines:
        print(f"{c:.2f}  {t}")

    fields = extract_fields(lines)
    print("\n--- Extracted Fields ---")
    for k, v in fields.items():
        print(f"{k:24}: {v}")

    advice = build_advice(fields)
    print("\n--- Assistant ---")
    for a in advice:
        print("-", a)

    if args.speak:
        msg = (f"Medicine {fields['medicine name (guess)']}, strength {fields['dosage/strength']}, "
               f"expiry {fields['expiry']}, batch {fields['batch']}. " + " ".join(advice))
        speak(msg)


if __name__ == "__main__":
    main()
