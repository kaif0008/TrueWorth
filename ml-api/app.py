from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from pymongo import MongoClient
from bson import ObjectId
import pickle
import numpy as np
import os
from datetime import datetime

# Flask setup
app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("SECRET_KEY", "mysecretkey")

# MongoDB Connection
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/salarydb")
client = MongoClient(MONGO_URI)
db = client["salarydb"]

users_col = db["users"]
history_col = db["history"]

# ------------------------------
# Load ML Model
# ------------------------------
model = pickle.load(open("salary_model.pkl", "rb"))

# ------------------------------
# Helper (Get logged-in user)
# ------------------------------
def current_user():
    if "user_id" not in session:
        return None
    return users_col.find_one({"_id": ObjectId(session["user_id"])})

# ------------------------------
# ROUTES
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html", user=current_user())


# ========== REGISTER ==========
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    name = request.form["name"]
    email = request.form["email"]
    password = request.form["password"]

    if users_col.find_one({"email": email}):
        flash("Email already registered!", "danger")
        return redirect("/register")

    hashed_pw = generate_password_hash(password)
    user = {"name": name, "email": email, "password": hashed_pw}

    user_id = users_col.insert_one(user).inserted_id
    session["user_id"] = str(user_id)
    flash("Registration Successful!", "success")
    return redirect("/")


# ========== LOGIN ==========
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = request.form["email"]
    password = request.form["password"]

    user = users_col.find_one({"email": email})
    if not user or not check_password_hash(user["password"], password):
        flash("Invalid email or password!", "danger")
        return redirect("/login")

    session["user_id"] = str(user["_id"])
    flash("Login Successful!", "success")
    return redirect("/")


# ========== LOGOUT ==========
@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully!", "info")
    return redirect("/")


# ========== PREDICT API ==========
@app.route("/predict", methods=["POST"])
def predict():

    # Validate JSON input
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON received"}), 400

    try:
        # Encoding maps
        education_map = {"High School": 1, "Bachelor": 0, "Master": 2, "PhD": 3}
        location_map  = {"Urban": 2, "Suburban": 1, "Rural": 0}
        job_map       = {"Engineer": 2, "Manager": 3, "Director": 1, "Analyst": 0}
        gender_map    = {"Male": 1, "Female": 0}

        # Preprocess features
        processed = [
            education_map.get(data.get("education"), 0),
            float(data.get("experience", 0)),
            location_map.get(data.get("location"), 0),
            job_map.get(data.get("jobTitle"), 0),
            float(data.get("age", 0)),
            gender_map.get(data.get("gender"), 0)
        ]

        # Predict salary
        prediction = float(model.predict([processed])[0])
        predicted_value = round(prediction, 2)

        # -------------------------
        # Save to history ONLY if user is logged in
        # -------------------------
        user = current_user()

        if user:  # ONLY store for logged-in users
            try:
                history_col.insert_one({
                    "user_id": str(user["_id"]),
                    "input_data": data,
                    "predicted_salary": predicted_value,
                    "time": datetime.now()
                })
            except Exception as db_error:
                print(f"[History Save Error]: {db_error}")

        # -------------------------
        # Return the prediction
        # -------------------------
        return jsonify({"predicted_salary": predicted_value})

    except Exception as e:
        return jsonify({"error": "Prediction failed", "details": str(e)}), 500


# ========== HISTORY PAGE ==========
@app.route("/history")
def history():
    user = current_user()
    if not user:
        flash("Please login to view history!", "warning")
        return redirect("/login")

    items = list(history_col.find({"user_id": str(user["_id"])}).sort("time", -1))
    
    for i in items:
        i["_id"] = str(i["_id"])
        i["time"] = i["time"].strftime("%Y-%m-%d %H:%M:%S")

    return render_template("history.html", user=user, history=items)


# Run App
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

