import cv2
import numpy as np
import os
import tensorflow as tf
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# -----------------------------
# Settings
# -----------------------------
MODEL_PATH = "vitamin_model.tflite"
BODY_PARTS = ["eye", "skin", "tongue", "nail"]
CLASS_LABELS = ["Normal", "Vitamin A Deficiency", "Vitamin B12 Deficiency", "Vitamin D Deficiency"]

# Food recommendations
FOOD_RECOMMENDATIONS = {
    "Vitamin A Deficiency": ["Carrots", "Sweet potatoes", "Spinach", "Kale", "Mango", "Eggs"],
    "Vitamin B12 Deficiency": ["Fish", "Eggs", "Milk", "Cheese", "Chicken"],
    "Vitamin D Deficiency": ["Fatty fish", "Egg yolks", "Fortified milk", "Mushrooms"]
}

# Translations
TRANSLATIONS = {
    "en": {
        "title": "Vitamin Deficiency Detection Report",
        "patient": "Patient",
        "analysis": "Analysis Results",
        "final": "Final Diagnosis",
        "foods": "Recommended Foods",
        "status_normal": "🟢 Overall Status: Normal – No Deficiency Detected",
        "status_moderate": "🟠 Moderate Risk – Possible Deficiency",
        "status_high": "🔴 High Deficiency Risk – Consult Doctor"
    },
    "hi": {
        "title": "विटामिन की कमी की जांच रिपोर्ट",
        "patient": "रोगी",
        "analysis": "विश्लेषण परिणाम",
        "final": "अंतिम निदान",
        "foods": "अनुशंसित भोजन",
        "status_normal": "🟢 कुल स्थिति: सामान्य – कोई कमी नहीं",
        "status_moderate": "🟠 मध्यम जोखिम – संभव कमी",
        "status_high": "🔴 उच्च कमी जोखिम – डॉक्टर से संपर्क करें"
    },
    "ta": {
        "title": "விட்டமின் குறைபாடு கண்டறிதல் அறிக்கை",
        "patient": "நோயாளர்",
        "analysis": "பகுப்பாய்வு முடிவுகள்",
        "final": "இறுதி நோயறிதல்",
        "foods": "பரிந்துரைக்கப்பட்ட உணவுகள்",
        "status_normal": "🟢 மொத்த நிலை: சாதாரணம் – குறைபாடு இல்லை",
        "status_moderate": "🟠 மிதமான அபாயம் – குறைபாடு இருக்கலாம்",
        "status_high": "🔴 அதிக அபாயம் – மருத்துவரை அணுகவும்"
    }
}

# -----------------------------
# Load TFLite model
# -----------------------------
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


# -----------------------------
# Preprocess image
# -----------------------------
def preprocess_image(image):
    img = cv2.resize(image, (224, 224))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


# -----------------------------
# Prediction
# -----------------------------
def predict_image(image):
    processed = preprocess_image(image)
    interpreter.set_tensor(input_details[0]['index'], processed)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    class_id = np.argmax(output)
    confidence = float(output[0][class_id])
    return CLASS_LABELS[class_id], confidence


# -----------------------------
# Capture image
# -----------------------------
def capture_image(part_name, save_path):
    cap = cv2.VideoCapture(0)
    print(f"\n📸 Place your {part_name.upper()} in front of the camera. Press 's' to capture, 'q' to skip.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera error.")
            break

        cv2.imshow(f"Capture {part_name}", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):  # Save
            cv2.imwrite(save_path, frame)
            print(f"✅ Saved {save_path}")
            break
        elif key == ord('q'):  # Skip
            print("⏭ Skipped.")
            break

    cap.release()
    cv2.destroyAllWindows()
    return save_path if os.path.exists(save_path) else None


# -----------------------------
# Risk decision
# -----------------------------
def risk_decision(predictions, lang):
    t = TRANSLATIONS[lang]

    if all(label == "Normal" for _, label, _ in predictions):
        return t["status_normal"]

    avg_conf = sum(conf for _, _, conf in predictions) / len(predictions)
    if avg_conf > 0.75:
        return t["status_high"]
    elif avg_conf > 0.4:
        return t["status_moderate"]
    else:
        return t["status_normal"]


# -----------------------------
# Save PDF Report
# -----------------------------
def save_report(patient_folder, patient_name, predictions, diagnosis, lang):
    t = TRANSLATIONS[lang]
    report_path = os.path.join(patient_folder, f"{patient_name}_report.pdf")
    c = canvas.Canvas(report_path, pagesize=A4)
    width, height = A4

    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, height - 50, t["title"])

    # Patient name
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"{t['patient']}: {patient_name}")

    # Predictions
    y = height - 120
    c.drawString(50, y, t["analysis"] + ":")
    y -= 20
    for part, label, conf in predictions:
        c.drawString(70, y, f"{part.capitalize()}: {label} ({conf*100:.2f}%)")
        y -= 20

    # Final Diagnosis
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y - 20, f"{t['final']}: {diagnosis}")

    # Food recommendations
    deficiencies = [label for _, label, _ in predictions if label != "Normal"]
    if deficiencies:
        y -= 60
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, t["foods"] + ":")
        y -= 20
        c.setFont("Helvetica", 12)
        for deficiency in deficiencies:
            foods = ", ".join(FOOD_RECOMMENDATIONS.get(deficiency, []))
            c.drawString(70, y, f"{deficiency}: {foods}")
            y -= 20

    c.save()
    print(f"📄 PDF Report saved: {report_path}")


# -----------------------------
# Main Program
# -----------------------------
def run_diagnosis():
    patient_name = input("Enter patient name: ")
    lang = input("Choose language (en=English, hi=Hindi, ta=Tamil): ").strip().lower()
    if lang not in TRANSLATIONS:
        lang = "en"

    patient_folder = os.path.join("images", patient_name)
    os.makedirs(patient_folder, exist_ok=True)

    predictions = []

    print("\n🩺 VITAMIN DEFICIENCY DETECTION SYSTEM")
    print("--------------------------------------")

    for part in BODY_PARTS:
        path = os.path.join(patient_folder, f"{part}.jpg")
        captured_path = capture_image(part, path)
        if not captured_path:
            continue

        img = cv2.imread(captured_path)
        label, conf = predict_image(img)
        predictions.append((part, label, conf))

    # Print summary
    print("\n=== Summary ===")
    for part, label, conf in predictions:
        emoji = "🟢" if label == "Normal" else "🔴"
        print(f"{emoji} {part.capitalize()}: {label} ({conf*100:.2f}%)")

    final_diagnosis = risk_decision(predictions, lang)
    print(f"\n🧠 Final diagnosis: {final_diagnosis}")

    save_report(patient_folder, patient_name, predictions, final_diagnosis, lang)


# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    run_diagnosis()
