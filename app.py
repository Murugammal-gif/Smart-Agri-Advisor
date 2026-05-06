from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from datetime import datetime
from gtts import gTTS
import os

app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = 'supersecretkey_smartagri_2026'

# == USER DATABASE ==
users_db = {}

# === LOAD MODEL ===
try:
    model = tf.keras.models.load_model('model.h5')
    with open('classes.txt', 'r', encoding='utf-8') as f:
        disease_names = [line.strip() for line in f.readlines()]
    print("✅ Model Loaded Successfully!")
except Exception as e:
    print(f"⚠️ Model Loading Error: {e}")
    model = None
    disease_names = []

# ===================== AUTH ROUTES =====================

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if not username or not email or not password:
            return "All fields are required! <a href='/register'>Try Again</a>"

        if password != confirm_password:
            return "Password and Confirm Password do not match! <a href='/register'>Try Again</a>"

        if username in users_db:
            return "Username already exists! <a href='/register'>Try Again</a>"

        users_db[username] = {"email": email, "password": password}
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')

        for username, data in users_db.items():
            if data["email"] == email:
                session['user'] = username
                session['email'] = email
                return redirect(url_for('home'))

        return "Email not found. Please <a href='/register'>Register</a> first."

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))


# ===================== MAIN ROUTES =====================

@app.route('/')
def home():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', username=session['user'])


def predict_disease(img_path):
    if not model:
        return {"error": "Model not loaded"}

    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array)
    class_index = np.argmax(predictions[0])
    confidence = float(predictions[0][class_index] * 100)

    raw_class = disease_names[class_index]

    if '___' in raw_class:
        plant, disease = raw_class.split('___', 1)
        disease = disease.replace('_', ' ').title()
    else:
        plant = raw_class.replace('_', ' ').title()
        disease = "Healthy"

    plant = plant.replace('_', ' ').title()

    tamil_text = f"கண்டறியப்பட்டது: {plant}\nநோய்: {disease}\nநம்பிக்கை: {confidence:.2f}%"

    audio_url = None
    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        voice_file = f"result_{ts}.mp3"
        full_text = f"{plant} இலையில் {disease} கண்டறியப்பட்டது. நம்பிக்கை {confidence:.1f} சதவீதம்."
        gTTS(text=full_text, lang='ta', slow=False).save(f"static/{voice_file}")
        audio_url = f"/static/{voice_file}"
    except:
        pass

    return {
        "crop": plant,
        "disease": disease,
        "confidence": f"{confidence:.2f}%",
        "tamil_text": tamil_text,
        "fertilizer": "Fungicide + Neem Oil தெளிக்கவும். Affected leaves-ஐ அகற்றவும்.",
        "audio": audio_url,
        "temp": "32°C",
        "weather_desc": "Cloudy",
        "market_price": "₹35-45/kg",
        "irrigation": "Auto ON - Motor தானாக இயங்கும்"
    }


@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session:
        return jsonify({"error": "Please Login First"}), 401

    file = request.files.get('file')
    if not file or file.filename == '':
        return jsonify({"error": "No image file uploaded"}), 400

    try:
        if os.path.exists('temp_leaf.jpg'):
            os.remove('temp_leaf.jpg')
        
        file.save('temp_leaf.jpg')
        data = predict_disease('temp_leaf.jpg')
        return jsonify(data)
        
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500


if __name__ == '__main__':
    os.makedirs('static', exist_ok=True)
    app.run(debug=True)