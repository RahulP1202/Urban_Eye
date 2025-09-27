#!/usr/bin/env python3
"""
Single Image Road Severity Prediction Script
This script loads a trained MobileNetV2 model and predicts road damage severity
from a single road image.
"""

import tensorflow as tf
import numpy as np
from PIL import Image
import os
import sys

def load_trained_model(model_path='road_severity_mobilenetv2.h5'):
    """
    Load the trained MobileNetV2 model
    """
    print("Loading trained model...")
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        print("Please ensure you have trained the model first.")
        return None
    
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"✅ Model loaded successfully from {model_path}")
        print(f"   Model name: {model.name}")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Preprocess a single image for prediction
    """
    print(f"Processing image: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return None
    
    try:
        # Load image using PIL
        image = Image.open(image_path)
        original_size = image.size
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            print(f"   Converting from {image.mode} to RGB")
            image = image.convert('RGB')
        
        # Resize to target size (224x224)
        image = image.resize(target_size)
        
        # Convert to numpy array
        image_array = np.array(image)
        
        # Normalize pixel values to [0, 1]
        image_array = image_array.astype(np.float32) / 255.0
        
        # Expand dimensions to add batch dimension (1, 224, 224, 3)
        image_batch = np.expand_dims(image_array, axis=0)
        
        print(f"✅ Image preprocessed successfully")
        print(f"   Original size: {original_size}")
        print(f"   Resized to: {target_size}")
        print(f"   Normalized to: [0, 1]")
        print(f"   Batch shape: {image_batch.shape}")
        
        return image_batch
        
    except Exception as e:
        print(f"❌ Error preprocessing image: {e}")
        return None

def predict_severity(model, image_batch):
    """
    Predict road severity using the trained model
    """
    print("\nMaking prediction...")
    
    try:
        # Get prediction probabilities
        predictions = model.predict(image_batch, verbose=0)
        
        # Get predicted class index
        predicted_class_idx = np.argmax(predictions[0])
        
        # Get confidence score
        confidence = predictions[0][predicted_class_idx]
        
        # Map class index to label
        class_labels = ['low', 'medium', 'high']
        predicted_label = class_labels[predicted_class_idx]
        
        print(f"✅ Prediction completed")
        print(f"   Predicted class: {predicted_label}")
        print(f"   Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
        
        # Print all class probabilities
        print(f"\nClass probabilities:")
        for i, (label, prob) in enumerate(zip(class_labels, predictions[0])):
            print(f"   {label:6s}: {prob:.4f} ({prob*100:.2f}%)")
        
        return predicted_label, confidence, predictions[0]
        
    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        return None, None, None

def predict_single_image(image_path, model_path='road_severity_mobilenetv2.h5'):
    """
    Complete prediction pipeline for a single image
    """
    print("Road Severity Prediction")
    print("="*50)
    
    # Load model
    model = load_trained_model(model_path)
    if model is None:
        return None
    
    # Preprocess image
    image_batch = preprocess_image(image_path)
    if image_batch is None:
        return None
    
    # Make prediction
    predicted_label, confidence, probabilities = predict_severity(model, image_batch)
    if predicted_label is None:
        return None
    
    print("\n" + "="*50)
    print("PREDICTION RESULT")
    print("="*50)
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Predicted Severity: {predicted_label.upper()}")
    print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
    print("="*50)
    
    return predicted_label, confidence, probabilities

def main():
    """
    Main function for command line usage
    """
    if len(sys.argv) != 2:
        print("Usage: python predict_single_image.py <image_path>")
        print("Example: python predict_single_image.py new_road_image.jpg")
        return
    
    image_path = sys.argv[1]
    
    # Make prediction
    result = predict_single_image(image_path)
    
    if result is not None:
        predicted_label, confidence, probabilities = result
        print(f"\n🎯 Final Result: {predicted_label.upper()} severity")
    else:
        print("\n❌ Prediction failed")

if __name__ == "__main__":
    main()
