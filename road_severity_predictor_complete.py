#!/usr/bin/env python3
"""
Complete Road Severity Prediction Script
This script provides a comprehensive solution for predicting road damage severity
from single images using a trained MobileNetV2 model.
"""

import tensorflow as tf
import numpy as np
from PIL import Image
import os
import sys
import argparse

class RoadSeverityPredictor:
    """
    Road severity prediction class
    """
    
    def __init__(self, model_path='road_severity_mobilenetv2.h5'):
        """
        Initialize the predictor with a trained model
        """
        self.model_path = model_path
        self.model = None
        self.class_labels = ['low', 'medium', 'high']
        self.load_model()
    
    def load_model(self):
        """
        Load the trained MobileNetV2 model
        """
        print("Loading trained model...")
        
        if not os.path.exists(self.model_path):
            print(f"❌ Model file not found: {self.model_path}")
            print("Please ensure you have trained the model first.")
            return False
        
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"✅ Model loaded successfully from {self.model_path}")
            print(f"   Model name: {self.model.name}")
            print(f"   Input shape: {self.model.input_shape}")
            print(f"   Output shape: {self.model.output_shape}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def preprocess_image(self, image_path, target_size=(224, 224)):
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
    
    def predict(self, image_batch):
        """
        Make prediction using the trained model
        """
        if self.model is None:
            print("❌ Model not loaded")
            return None
        
        print("\nMaking prediction...")
        
        try:
            # Get prediction probabilities
            predictions = self.model.predict(image_batch, verbose=0)
            
            # Get predicted class index
            predicted_class_idx = np.argmax(predictions[0])
            
            # Get confidence score
            confidence = predictions[0][predicted_class_idx]
            
            # Get predicted label
            predicted_label = self.class_labels[predicted_class_idx]
            
            print(f"✅ Prediction completed")
            print(f"   Predicted class: {predicted_label}")
            print(f"   Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
            
            return predicted_label, confidence, predictions[0]
            
        except Exception as e:
            print(f"❌ Error making prediction: {e}")
            return None
    
    def predict_from_file(self, image_path):
        """
        Complete prediction pipeline for a single image file
        """
        print("Road Severity Prediction")
        print("="*50)
        
        # Preprocess image
        image_batch = self.preprocess_image(image_path)
        if image_batch is None:
            return None
        
        # Make prediction
        result = self.predict(image_batch)
        if result is None:
            return None
        
        predicted_label, confidence, probabilities = result
        
        # Print detailed results
        print(f"\nClass probabilities:")
        for i, (label, prob) in enumerate(zip(self.class_labels, probabilities)):
            print(f"   {label:6s}: {prob:.4f} ({prob*100:.2f}%)")
        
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
    parser = argparse.ArgumentParser(description='Predict road damage severity from images')
    parser.add_argument('image_path', help='Path to the road image file')
    parser.add_argument('--model', default='road_severity_mobilenetv2.h5', 
                       help='Path to the trained model file')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = RoadSeverityPredictor(args.model)
    
    if not predictor.model:
        print("❌ Failed to load model. Exiting.")
        return
    
    # Single image prediction
    result = predictor.predict_from_file(args.image_path)
    
    if result is not None:
        predicted_label, confidence, probabilities = result
        print(f"\n🎯 Final Result: {predicted_label.upper()} severity")
    else:
        print("\n❌ Prediction failed")

if __name__ == "__main__":
    main()
