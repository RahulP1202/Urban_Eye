#!/usr/bin/env python3
"""
Road Severity Classification Web App
Flask web application for testing the trained MobileNetV2 model
"""

import os
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image
import tensorflow as tf
from datetime import datetime
import json

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'road_severity_classification'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

# Global variables for model
model = None
class_labels = ['high', 'low', 'medium']  # Based on training class indices
model_loaded = False

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """Load the trained model with better error handling"""
    global model, model_loaded
    model_path = 'road_severity_mobilenetv2.h5'
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        model_loaded = False
        return False
    
    try:
        # Suppress TensorFlow warnings
        import warnings
        warnings.filterwarnings('ignore')
        
        # Load model with custom objects if needed
        model = tf.keras.models.load_model(model_path, compile=False)
        
        # Recompile the model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"✅ Model loaded successfully: {model_path}")
        print(f"   Model name: {model.name}")
        print(f"   Input shape: {model.input_shape}")
        model_loaded = True
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print(f"   Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        model_loaded = False
        return False

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess image for prediction"""
    try:
        # Load and resize image
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image = image.resize(target_size)
        image_array = np.array(image)
        
        # Normalize to [0, 1]
        image_array = image_array.astype(np.float32) / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_array, axis=0)
        
        return image_batch
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

def predict_image(image_path):
    """Make prediction on uploaded image"""
    global model, model_loaded
    
    # Try to load model if not loaded
    if not model_loaded or model is None:
        print("🔄 Model not loaded, attempting to load...")
        if not load_model():
            return None, "Model not loaded and failed to load"
    
    try:
        # Preprocess image
        image_batch = preprocess_image(image_path)
        if image_batch is None:
            return None, "Error preprocessing image"
        
        # Make prediction
        predictions = model.predict(image_batch, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        predicted_label = class_labels[predicted_class_idx]
        
        # Get all class probabilities
        probabilities = {
            class_labels[i]: float(predictions[0][i]) 
            for i in range(len(class_labels))
        }
        
        return {
            'predicted_class': predicted_label,
            'confidence': float(confidence),
            'probabilities': probabilities
        }, None
         
    except Exception as e:
        return None, f"Prediction error: {str(e)}"

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and prediction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Secure filename and save
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Create uploads directory if it doesn't exist
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            
            # Save file
            file.save(filepath)
            
            # Make prediction
            result, error = predict_image(filepath)
            
            if error:
                return jsonify({'error': error}), 500
            
            # Add file info to result
            result['filename'] = filename
            result['file_size'] = os.path.getsize(filepath)
            
            return jsonify(result)
            
        except Exception as e:
            return jsonify({'error': f'Upload error: {str(e)}'}), 500
    else:
        return jsonify({'error': 'Invalid file type'}), 400

@app.route('/health')
def health():
    """Health check endpoint"""
    global model_loaded, model
    model_status = "loaded" if (model_loaded and model is not None) else "not loaded"
    return jsonify({
        'status': 'healthy',
        'model_status': model_status,
        'model_loaded': model_loaded,
        'model_exists': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/model_info')
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_name': model.name,
        'input_shape': model.input_shape,
        'output_shape': model.output_shape,
        'total_params': model.count_params(),
        'class_labels': class_labels
    })

if __name__ == '__main__':
    print("🚀 Starting Road Severity Classification Web App")
    print("="*60)
    
    # Create uploads directory
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # Load model with retry mechanism
    max_retries = 3
    for attempt in range(max_retries):
        print(f"🔄 Attempting to load model (attempt {attempt + 1}/{max_retries})...")
        
        if load_model():
            print("✅ Model loaded successfully!")
            print("🌐 Starting web server...")
            print("📱 Open your browser and go to: http://localhost:5000")
            print("="*60)
            
            # Run Flask app
            try:
                app.run(debug=False, host='0.0.0.0', port=5000)
            except Exception as e:
                print(f"❌ Error starting web server: {e}")
            break
        else:
            if attempt < max_retries - 1:
                print(f"⚠️ Model loading failed, retrying in 2 seconds...")
                import time
                time.sleep(2)
            else:
                print("❌ Failed to load model after all attempts.")
                print("Please check if 'road_severity_mobilenetv2.h5' exists.")
                print("Make sure you have trained the model first.")
                print("Try running: python end_to_end_training.py")
