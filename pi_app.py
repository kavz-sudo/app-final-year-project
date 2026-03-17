# app.py
import os
import json
import shutil
import threading
import time
from flask import Flask, render_template, request, redirect, url_for, session, Response, send_from_directory, flash
import cv2
import numpy as np
import skfuzzy as fuzz
from tensorflow.keras.models import load_model
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from reportlab.lib.utils import ImageReader
from datetime import datetime
import atexit

# ---------------------------
# Configuration
# ---------------------------
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(APP_ROOT, "static")
USERS_FILE = os.path.join(APP_ROOT, "users.json")

# Path to your model file (keep as you had it)
MODEL_PATH = os.path.join(APP_ROOT, "vitamin_model_mobilenet.h5")  # path to your .tflite file

# Capture folder (temporary during capture)
CAPTURE_FOLDER = os.path.join(STATIC_DIR, "captures")

# Final storage folders
PATIENT_DIR = os.path.join(STATIC_DIR, "patient_records")
EMERGENCY_DIR = os.path.join(STATIC_DIR, "emergency_records")

# Ensure directories exist
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(CAPTURE_FOLDER, exist_ok=True)
os.makedirs(PATIENT_DIR, exist_ok=True)
os.makedirs(EMERGENCY_DIR, exist_ok=True)

# users.json
if not os.path.exists(USERS_FILE):
    with open(USERS_FILE, "w") as f:
        json.dump({}, f)

# ---------------------------
# Flask setup
# ---------------------------
app = Flask(__name__, static_folder="static")
app.secret_key = "replace_this_with_a_strong_secret"

# ---------------------------
# Camera setup
# -------------------------
# ---------------------------
# Camera setup (auto-detect)
# -------------------------------
# ---------------------------
# Camera setup (USB compatible)
# ---------------------------

def init_camera():
    """Try to find a working USB camera"""
    print("🔍 Scanning for cameras...")
    for index in range(0, 5):
        cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # CAP_DSHOW helps on Windows

        if not cam.isOpened():
            print(f"❌ No camera at index {index}")
            cam.release()
            continue

        ret, frame = cam.read()
        if ret and frame is not None:
            print(f"✅ Camera working at index {index}")
            # ✅ Keep this camera open and use it
            return cam, index
        else:
            print(f"⚠️ Opened but no frame at index {index}")
            cam.release()

    raise RuntimeError("❌ No working camera found!")


# 🔹 Use the SAME camera object we just opened
camera, CAM_INDEX = init_camera()
camera_lock = threading.Lock()

# Optional: set resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


def gen_frames():
    """Stream camera feed to web browser"""
    while True:
        with camera_lock:
            success, frame = camera.read()
        if not success or frame is None:
            print("⚠️ Camera frame not captured.")
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            _, buffer = cv2.imencode('.jpg', blank)
        else:
            _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
  

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ---------------------------
# Load model and utilities
# ---------------------------
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# Get input/output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

class_labels = ['Normal', 'Vitamin A Deficiency', 'Vitamin B12 Deficiency', 'Vitamin D Deficiency']
food_recommendations = {
    "Vitamin A Deficiency": ["Carrots", "Sweet potatoes", "Spinach", "Kale", "Mango", "Pumpkin", "Red bell peppers", "Eggs", "Milk"],
    "Vitamin B12 Deficiency": ["Fish (salmon, tuna)", "Eggs", "Milk", "Cheese", "Yogurt", "Fortified cereals", "Chicken", "Beef"],
    "Vitamin D Deficiency": ["Fatty fish (salmon, mackerel)", "Egg yolks", "Fortified milk", "Fortified cereals", "Mushrooms", "Cheese"]
}

def preprocess_image(img):
    img = cv2.resize(img, (224, 224))
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)

def predict_image(path):
    if not os.path.exists(path):
        return "Normal", 0.0
    img = cv2.imread(path)
    if img is None:
        return "Normal", 0.0

    img = cv2.resize(img, (224, 224))
    img = img.astype(np.float32) / 255.0
    input_data = np.expand_dims(img, axis=0)

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])[0]

    idx = int(np.argmax(preds))
    conf = float(preds[idx])
    return class_labels[idx], conf

def fuzzy_decision(confidences):
    if not confidences:
        return "Low"
    x = np.arange(0, 1.01, 0.01)
    high = fuzz.trimf(x, [0.6, 0.8, 1.0])
    medium = fuzz.trimf(x, [0.3, 0.5, 0.7])
    low = fuzz.trimf(x, [0.0, 0.2, 0.4])

    total = 0.0
    for c in confidences:
        hv = fuzz.interp_membership(x, high, c)
        mv = fuzz.interp_membership(x, medium, c)
        total += (2.0 * hv + 1.0 * mv)
    score = total / (2.0 * len(confidences))
    if score > 0.90:
        return "High"
    elif score > 0.7:
        return "Moderate"
    else:
        return "Low"

# ---------------------------
# PDF saving (uses patient folder inside STATIC_DIR)
# ---------------------------
def save_report_pdf(patient_name, predictions, final_diagnosis, final_labels, is_emergency=False):
    """
    Save patient's report (PDF + captured images) in:
      STATIC_DIR/patient_records/<safe_name>  or  STATIC_DIR/emergency_records/<safe_name>
    """
    from reportlab.lib.units import inch

    safe_name = secure_filename(patient_name) or "patient"
    base_folder = EMERGENCY_DIR if is_emergency else PATIENT_DIR
    patient_folder = os.path.join(base_folder, safe_name)
    os.makedirs(patient_folder, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(patient_folder, f"{safe_name}_report_{timestamp}.pdf")

    c = canvas.Canvas(report_path, pagesize=A4)
    width, height = A4
    y = height - 60

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(width / 2, y, "Vitamin Deficiency Detection Report")
    y -= 40

    c.setFont("Helvetica", 12)
    c.drawString(50, y, f"Patient Name: {patient_name}")
    y -= 20
    c.drawString(50, y, f"Date: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
    y -= 40

    # Captured images (2x2)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Captured Images:")
    y -= 20

    img_w = 2.3 * inch
    img_h = 2.0 * inch
    x_positions = [50, 300]
    y_positions = [y - img_h, y - (img_h * 2) - 20]

    image_parts = ["eyes", "skin", "tongue", "nail"]
    idx = 0
    for row in range(2):
        for col in range(2):
            if idx < len(image_parts):
                part = image_parts[idx]
                img_path = os.path.join(patient_folder, f"{part}.jpg")
                if os.path.exists(img_path):
                    try:
                        c.drawImage(ImageReader(img_path),
                                    x_positions[col], y_positions[row],
                                    width=img_w, height=img_h, preserveAspectRatio=True)
                        c.setFont("Helvetica", 10)
                        c.drawCentredString(x_positions[col] + img_w / 2, y_positions[row] - 12, part.capitalize())
                    except Exception as e:
                        print(f"⚠️ Could not add image {part}: {e}")
            idx += 1

    y = y_positions[-1] - 60

    # Analysis results
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Analysis Results:")
    y -= 20
    c.setFont("Helvetica", 12)

    if predictions:
        for part, label, conf in predictions:
            c.drawString(70, y, f"{part.capitalize():<8} → {label:<25} ({conf * 100:.2f}%)")
            y -= 18
            if y < 100:
                c.showPage()
                y = height - 70
    else:
        c.drawString(70, y, "No captured data available.")
        y -= 20

    # Final diagnosis
    y -= 10
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Final Diagnosis:")
    y -= 25
    c.setFont("Helvetica", 12)
    diagnosis_text = {
        "Low": "🟢  Maintain Health",
        "Moderate": "🟠  Consult Doctor",
        "High": "🔴  Immediate Attention Required"
    }.get(final_diagnosis, final_diagnosis)
    c.drawString(70, y, diagnosis_text)
    y -= 40

    # Food recommendations
    if final_labels:
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y, "Recommended Foods:")
        y -= 20
        c.setFont("Helvetica", 12)
        for deficiency in final_labels:
            foods = food_recommendations.get(deficiency, [])
            if foods:
                c.drawString(70, y, f"{deficiency}: {', '.join(foods)}")
                y -= 18
                if y < 100:
                    c.showPage()
                    y = height - 70
    else:
        c.setFont("Helvetica", 12)
        c.drawString(70, y, "No deficiencies detected. Maintain a balanced diet.")
        y -= 20

    # Footer
    c.setFont("Helvetica-Oblique", 10)
    c.drawCentredString(width / 2, 40, "Auto-generated by Vitamin Deficiency Detection System © 2025")

    c.save()
    print(f"✅ Report saved successfully at: {report_path}")
    return report_path

# ---------------------------
# User helpers
# ---------------------------
def load_users():
    with open(USERS_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

# ---------------------------
# Routes (auth + flows)
# ---------------------------
@app.route("/", methods=["GET"])
def root():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    users = load_users()
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username in users and users[username]["password"] == password:
            session["user"] = username
            flash("Login successful!", "success")
            return redirect(url_for("main_menu"))
        else:
            flash("Invalid username or password. Please try again.", "danger")
    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        fullname = request.form.get("fullname")
        username = request.form.get("username")
        dob = request.form.get("dob")
        phone = request.form.get("phone")
        password = request.form.get("password")
        confirm_password = request.form.get("confirm_password")
        if not all([fullname, username, dob, phone, password, confirm_password]):
            flash("Please fill in all fields.", "warning")
            return render_template("register.html")
        if password != confirm_password:
            flash("Passwords do not match!", "danger")
            return render_template("register.html")
        users = load_users()
        if username in users:
            flash("Username already exists. Please choose another one.", "danger")
            return render_template("register.html")
        users[username] = {"fullname": fullname, "dob": dob, "phone": phone, "password": password}
        save_users(users)
        flash("Account created successfully! You can now log in.", "success")
        return redirect(url_for("login"))
    return render_template("register.html")

@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        username = request.form["username"]
        year = request.form["year"]
        last4 = request.form["last4"]
        users = load_users()
        if username not in users:
            flash("User not found.", "danger")
        else:
            dob_year = users[username]["dob"].split("-")[0]
            if dob_year == year and users[username]["phone"].endswith(last4):
                session["reset_user"] = username
                return redirect(url_for("reset_password"))
            flash("Verification failed.", "danger")
    return render_template("forgot_password.html")

@app.route("/reset-password", methods=["GET", "POST"])
def reset_password():
    if "reset_user" not in session:
        return redirect(url_for("forgot_password"))
    if request.method == "POST":
        new_pass = generate_password_hash(request.form["password"])
        users = load_users()
        users[session["reset_user"]]["password"] = new_pass
        save_users(users)
        session.pop("reset_user", None)
        flash("Password reset successfully.", "success")
        return redirect(url_for("login"))
    return render_template("reset_password.html")

@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route('/records/<path:folder>/<filename>')
def serve_report(folder, filename):
    # folder will be relative to STATIC_DIR, e.g. "patient_records/kavi"
    full_folder_path = os.path.join(STATIC_DIR, folder)
    file_path = os.path.join(full_folder_path, filename)
    print(f"🔍 Requested file: {file_path}")
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return f"❌ File not found on server: {file_path}", 404
    return send_from_directory(full_folder_path, filename)

# Main menu / capture / result flows
@app.route("/main-menu")
def main_menu():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("main_menu.html")

@app.route("/patient-info", methods=["GET", "POST"])
def patient_info():
    if request.method == "POST":
        name = request.form["name"]
        age = request.form["age"]
        gender = request.form["gender"]
        session["patient"] = {"name": name, "age": age, "gender": gender}
        session["captured"] = {"eyes": False, "skin": False, "tongue": False, "nail": False}
        return redirect(url_for("capture", stage="eyes"))
    return render_template("patient_info.html")

@app.route("/capture/<stage>", methods=["GET", "POST"])
def capture(stage):
    patient = session.get("patient", {})
    captured = session.get("captured", {"eyes": False, "skin": False, "tongue": False, "nail": False})
    patient_name = patient.get("name", "unknown")
    safe_name = secure_filename(patient_name) or "patient"
    img_filename = f"{safe_name}_{stage}.jpg"
    img_path = os.path.join(CAPTURE_FOLDER, img_filename)

    if request.method == "POST":
        action = request.form.get("action")
        if action == "capture":
            with camera_lock:
                ret, frame = camera.read()
            if ret:
                cv2.imwrite(img_path, frame)
                captured[stage] = True
                session["captured"] = captured
        elif action == "retake":
            if os.path.exists(img_path):
                os.remove(img_path)
            captured[stage] = False
            session["captured"] = captured
        elif action == "next":
            if not captured.get(stage):
                flash("Please capture before continuing.", "warning")
                return render_template("capture.html", stage=stage, captured=captured)
            order = ["eyes", "skin", "tongue", "nail"]
            idx = order.index(stage)
            if idx < len(order) - 1:
                return redirect(url_for("capture", stage=order[idx + 1]))
            return redirect(url_for("result"))

    # show capture page (optionally pass thumbnail path if exists)
    preview_path = None
    if os.path.exists(img_path):
        preview_path = os.path.relpath(img_path, STATIC_DIR).replace("\\", "/")
    return render_template("capture.html", stage=stage, captured=captured, preview=preview_path)

@app.route('/result')
def result():
    if 'patient' not in session:
        return redirect(url_for('patient_info'))

    patient = session['patient']
    patient_name = patient.get('name', 'patient')
    safe_name = secure_filename(patient_name) or "patient"

    body_parts = ["eyes", "skin", "tongue", "nail"]
    predictions, confidences, image_paths = [], [], {}

    # Look for captures in CAPTURE_FOLDER named <safe_name>_<part>.jpg
    for part in body_parts:
        src_filename = f"{safe_name}_{part}.jpg"
        src_path = os.path.join(CAPTURE_FOLDER, src_filename)
        if os.path.exists(src_path):
            label, conf = predict_image(src_path)
            predictions.append((part, label, conf))
            confidences.append(conf)
            # relative path for HTML: e.g. "captures/<file>"
            image_paths[part] = os.path.join("captures", src_filename).replace("\\", "/")

    # final diagnosis
    final_diagnosis = fuzzy_decision(confidences)
    final_labels = [label for _, label, _ in predictions if label != "Normal"]

    # decide where to save final data
    is_emergency = final_diagnosis == "High"
    base_folder = EMERGENCY_DIR if is_emergency else PATIENT_DIR
    patient_folder = os.path.join(base_folder, safe_name)
    os.makedirs(patient_folder, exist_ok=True)

    # move images from captures -> patient folder and update image_paths to new relative locations
    for part in body_parts:
        src_filename = f"{safe_name}_{part}.jpg"
        src_path = os.path.join(CAPTURE_FOLDER, src_filename)
        dst_filename = f"{part}.jpg"
        dst_path = os.path.join(patient_folder, dst_filename)
        if os.path.exists(src_path):
            try:
                # replace will move across same disk; os.replace is fine
                os.replace(src_path, dst_path)
                # HTML relative path becomes: patient_records/<safe_name>/<part>.jpg
                rel = os.path.relpath(dst_path, STATIC_DIR).replace("\\", "/")
                image_paths[part] = rel
                print(f"Moved {src_path} -> {dst_path}")
            except Exception as e:
                print(f"Error moving {src_path} -> {dst_path}: {e}")

    # create PDF inside patient's folder (save_report_pdf will use PATIENT_DIR/EMERGENCY_DIR)
    report_path = save_report_pdf(
        patient_name=patient_name,
        predictions=predictions,
        final_diagnosis=final_diagnosis,
        final_labels=final_labels,
        is_emergency=is_emergency
    )

    # relative report path for front-end if you want to show "View Last Report"
    rel_report = os.path.relpath(report_path, STATIC_DIR).replace("\\", "/")

    # render result - templates should use image_paths keys (e.g. /static/{{ image_paths['eyes'] }})
    return render_template(
        'result.html',
        patient=patient,
        predictions=predictions,
        final_diagnosis=final_diagnosis,
        final_labels=final_labels,
        food_recommendations=food_recommendations,
        image_paths=image_paths,
        report_path=rel_report
    )

@app.route("/save-emergency", methods=["POST"])
def save_emergency():
    patient = session.get("patient", {})
    name = patient.get("name", "")
    safe_name = secure_filename(name) or "patient"
    # Copy most recent PDF from patient folder to emergency folder (if exists)
    src_folder = os.path.join(PATIENT_DIR, safe_name)
    if os.path.isdir(src_folder):
        pdfs = sorted([f for f in os.listdir(src_folder) if f.endswith(".pdf")])
        if pdfs:
            latest = pdfs[-1]
            src = os.path.join(src_folder, latest)
            dst_folder = os.path.join(EMERGENCY_DIR, safe_name)
            os.makedirs(dst_folder, exist_ok=True)
            dst = os.path.join(dst_folder, latest)
            shutil.copy(src, dst)
            flash("Report also saved to emergency records.", "success")
            return redirect(url_for("view_reports"))
    flash("No report found to copy.", "warning")
    return redirect(url_for("view_reports"))

@app.route("/view-reports")
def view_reports():
    def get_reports(folder_path):
        report_dict = {}
        if os.path.exists(folder_path):
            for patient in os.listdir(folder_path):
                patient_path = os.path.join(folder_path, patient)
                if os.path.isdir(patient_path):
                    pdfs = sorted([f for f in os.listdir(patient_path) if f.endswith(".pdf")])
                    if pdfs:
                        report_dict[patient] = pdfs
        return report_dict

    patient_reports = get_reports(PATIENT_DIR)
    emergency_reports = get_reports(EMERGENCY_DIR)

    return render_template("view_reports.html",
                           patient_reports=patient_reports,
                           emergency_reports=emergency_reports)

# cleanup camera on exit
def cleanup():
    try:
        camera.release()
    except:
        pass

atexit.register(cleanup)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
