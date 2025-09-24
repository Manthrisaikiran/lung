import os
import random
import smtplib
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing import image
from datetime import datetime
from PIL import Image




# ---------------------------
# Flask Config
# ---------------------------
app = Flask(__name__, template_folder="templates")
app.secret_key = "secretkey123"
@app.context_processor
def inject_datetime():
    return {"datetime": datetime}


# def is_likely_ct_scan(img_path):
#     try:
#         img = Image.open(img_path)

#         # ✅ CT scans are usually grayscale or 16-bit depth
#         if img.mode not in ["L", "I;16", "F"]:  
#             return False

#         # ✅ Resolution check (CT scans are usually not tiny)
#         w, h = img.size
#         if w < 150 or h < 150:
#             return False

#         return True
#     except Exception as e:
#         print("Validation error:", e)
#         return False

def is_likely_ct_scan(img_path):
    try:
        img = Image.open(img_path).convert("RGB")  # always standardize to RGB
        w, h = img.size

        # ✅ Resolution check (CT scans are not tiny icons)
        if w < 150 or h < 150:
            return False

        # ✅ Check color statistics
        arr = np.array(img)
        mean_per_channel = arr.mean(axis=(0,1))   # average per channel
        std_per_channel = arr.std(axis=(0,1))     # variation per channel

        # If all 3 channels are very similar → likely grayscale CT scan
        if np.std(mean_per_channel) < 15 and np.mean(std_per_channel) < 60:
            return True

        return False
    except Exception as e:
        print("Validation error:", e)
        return False

# Database setup (SQLite)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///lung_cancer.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)


# ---------------------------
# Database Models
# ---------------------------
class Admin(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_name = db.Column(db.String(100))
    age = db.Column(db.Integer)
    gender = db.Column(db.String(10))
    smoking_history = db.Column(db.String(50))
    family_history = db.Column(db.String(50))
    result = db.Column(db.String(50))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)


# ---------------------------
# ML Model Load
# ---------------------------
model = load_model("lung_cancer_multi_input_vgg16.h5")

# ✅ Define all classes your model predicts
class_names = ["normal", "adenocarcinoma", "large cell carcinoma", "squamous cell carcinoma"]


# def predict_lung_cancer(img_path, age, gender, smoking_history, family_history):
#     # ---- IMAGE INPUT ----
#     img = image.load_img(img_path, target_size=(224, 224))
#     img_array = image.img_to_array(img)
#     img_array = np.expand_dims(img_array, axis=0)
#     img_array = preprocess_input(img_array)

#     # ---- METADATA INPUT ----
#     gender_val = 1 if gender and gender.lower() == "male" else 0
#     smoking_val = 1 if smoking_history and smoking_history.lower() == "yes" else 0
#     family_val = 1 if family_history and family_history.lower() == "yes" else 0

#     meta_array = np.array([[int(age), gender_val, smoking_val, family_val]])

#     # ---- MODEL PREDICTION ----
#     preds = model.predict([img_array, meta_array])

#     class_index = np.argmax(preds[0])  # index of highest probability
#     result = class_names[class_index]

#     return result
def predict_lung_cancer(img_path, age, gender, smoking_history, family_history, threshold=0.6):
    # ---- IMAGE INPUT ----
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # ---- METADATA INPUT ----
    gender_val = 1 if gender and gender.lower() == "male" else 0
    smoking_val = 1 if smoking_history and smoking_history.lower() == "yes" else 0
    family_val = 1 if family_history and family_history.lower() == "yes" else 0

    meta_array = np.array([[int(age), gender_val, smoking_val, family_val]])

    # ---- MODEL PREDICTION ----
    preds = model.predict([img_array, meta_array])
    confidence = float(np.max(preds[0]))   # highest probability
    class_index = int(np.argmax(preds[0]))

    if confidence < threshold:
        result = "❌ Invalid or uncertain image. Please upload a valid lung CT scan."
    else:
        result = f"{class_names[class_index]} (confidence: {confidence:.2f})"
        

    return result


# ---------------------------
# Routes
# ---------------------------
@app.route("/")
def index():
    return render_template("index.html", datetime=datetime)


# ---------------------------
# Admin Authentication
# ---------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("username")
        password = request.form["password"]
        admin = Admin.query.filter_by(email=email).first()

        if admin and check_password_hash(admin.password, password):
            session["admin"] = admin.email
            flash("✅ Logged in successfully!", "success")
            return redirect(url_for("admin_dashboard"))
        else:
            flash("❌ Invalid credentials!", "danger")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("admin", None)
    flash("✅ Logged out successfully!", "info")
    return redirect(url_for("index"))


@app.route("/admin")
def admin_dashboard():
    if "admin" not in session:
        flash("⚠️ Please login first.", "warning")
        return redirect(url_for("login"))

    predictions = Prediction.query.all()
    return render_template("admin_dashboard.html", predictions=predictions, datetime=datetime)


# ---------------------------
# Lung Cancer Prediction
# ---------------------------
# @app.route("/predict", methods=["POST"])
# def predict():
#     if "image" not in request.files:
#         flash("❌ No file uploaded!", "danger")
#         return redirect(url_for("index"))

#     file = request.files["image"]
#     if file.filename == "":
#         flash("❌ No file selected!", "danger")
#         return redirect(url_for("index"))

#     # Save uploaded file
#     filepath = os.path.join("uploads", file.filename)
#     os.makedirs("uploads", exist_ok=True)
#     file.save(filepath)

#     # Collect patient data
#     patient_name = request.form.get("patient_name")
#     age = request.form.get("age")
#     gender = request.form.get("gender")
#     smoking_history = request.form.get("smoking_history")
#     family_history = request.form.get("family_history")

#     # Run model prediction
#     result = predict_lung_cancer(filepath, age, gender, smoking_history, family_history)
#     # 🚨 If invalid, stop here
#     if "Invalid" in result:
#         flash(result, "danger")
#         return redirect(url_for("index"))


#     # Save to DB
#     prediction = Prediction(
#         patient_name=patient_name,
#         age=age,
#         gender=gender,
#         smoking_history=smoking_history,
#         family_history=family_history,
#         result=result,
#     )
#     db.session.add(prediction)
#     db.session.commit()

#     # return render_template("result.html", result=result, prediction=prediction)
#     heatmap_img = None  # placeholder, until we add Grad-CAM

#     # ✅ Return template INSIDE the function
#     return render_template("result.html",
#                             result=result,
#                            prediction=prediction,
#         heatmap=heatmap_img
#     )
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        flash("❌ No file uploaded!", "danger")
        return redirect(url_for("index"))

    file = request.files["image"]
    if file.filename == "":
        flash("❌ No file selected!", "danger")
        return redirect(url_for("index"))

    # Save uploaded file
    filepath = os.path.join("uploads", file.filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(filepath)

    # 🚨 Validate image BEFORE running model
    if not is_likely_ct_scan(filepath):
        flash("❌ Invalid Image: Please upload a valid CT scan.", "danger")
        return redirect(url_for("index"))

    # Collect patient data
    patient_name = request.form.get("patient_name")
    age = request.form.get("age")
    gender = request.form.get("gender")
    smoking_history = request.form.get("smoking_history")
    family_history = request.form.get("family_history")

    # Run model prediction
    result = predict_lung_cancer(filepath, age, gender, smoking_history, family_history)

    # ✅ Save only valid predictions to DB
    prediction = Prediction(
        patient_name=patient_name,
        age=age,
        gender=gender,
        smoking_history=smoking_history,
        family_history=family_history,
        result=result,
    )
    db.session.add(prediction)
    db.session.commit()

    heatmap_img = None  # placeholder, until we add Grad-CAM

    return render_template(
        "result.html",
        result=result,
        prediction=prediction,
        heatmap=heatmap_img
    )



# ---------------------------
# Forgot Password Flow
# ---------------------------
EMAIL_FROM = "manthrisai3535@gmail.com"
EMAIL_APP_PASSWORD = "hpqzmuexcizalxxx"  # Use Gmail App Password


@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form["email"]
        admin = Admin.query.filter_by(email=email).first()

        if admin:
            otp = str(random.randint(100000, 999999))
            session["reset_email"] = email
            session["reset_otp"] = otp

            try:
                with smtplib.SMTP("smtp.gmail.com", 587) as server:
                    server.starttls()
                    server.login(EMAIL_FROM, EMAIL_APP_PASSWORD)
                    message = f"Subject: Password Reset OTP\n\nYour OTP is: {otp}"
                    server.sendmail(EMAIL_FROM, email, message)

                flash("✅ OTP sent to your email!", "info")
                return redirect(url_for("verify_otp"))
            except Exception as e:
                print("Email send error:", e)
                flash("❌ Failed to send OTP. Check email setup.", "danger")
        else:
            flash("❌ Email not registered!", "danger")

    return render_template("forgot_password.html")


@app.route("/verify_otp", methods=["GET", "POST"])
def verify_otp():
    if request.method == "POST":
        entered_otp = request.form["otp"]

        if entered_otp == session.get("reset_otp"):
            flash("✅ OTP verified! Please reset your password.", "success")
            return redirect(url_for("reset_password"))
        else:
            flash("❌ Invalid OTP!", "danger")

    return render_template("verify_otp.html")


@app.route("/reset_password", methods=["GET", "POST"])
def reset_password():
    if request.method == "POST":
        new_password = request.form["new_password"]
        confirm_password = request.form["confirm_password"]

        if new_password != confirm_password:
            flash("❌ Passwords do not match!", "danger")
            return redirect(url_for("reset_password"))

        admin = Admin.query.filter_by(email=session.get("reset_email")).first()
        if admin:
            admin.password = generate_password_hash(new_password)
            db.session.commit()
            session.pop("reset_email", None)
            session.pop("reset_otp", None)
            flash("✅ Password reset successfully! Please login.", "success")
            return redirect(url_for("login"))

    return render_template("reset_password.html")


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    with app.app_context():
        # ⚠️ Development only: drop and recreate all tables
        # db.drop_all()
        # db.create_all()

        # ✅ Create default admin if not already present
        default_email = "manthrisai3535@gmail.com"
        default_password = "admin123"
        if not Admin.query.filter_by(email=default_email).first():
            admin = Admin(email=default_email, password=generate_password_hash(default_password))
            db.session.add(admin)
            db.session.commit()
            print(f"✅ Default admin created: {default_email} / {default_password}")

    app.run(debug=True)
