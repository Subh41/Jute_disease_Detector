"""
Enhanced Prediction Module
Use the best trained model for disease prediction with detailed analysis
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DiseasePredictor:
    """Predict jute leaf diseases using trained models"""
    
    def __init__(self, model_path='models_saved/BEST_MODEL.h5'):
        """
        Initialize predictor with trained model
        
        Args:
            model_path (str): Path to trained model
        """
        self.model_path = model_path
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        logger.info(f"Loading model from {model_path}...")
        self.model = tf.keras.models.load_model(model_path)
        logger.info("✅ Model loaded successfully")
        
        # Class names (must match training)
        self.class_names = [
            "cercospora_leaf_spot",
            "golden_mosaic",
            "healthy"
        ]
        
        # Disease information
        self.disease_info = {
            "cercospora_leaf_spot": {
                "name": "Cercospora Leaf Spot",
                "description": "Brown circular spots with yellow edges appear on leaves",
                "severity": "High",
                "treatment": [
                    "Spray Mancozeb (0.2%) or Carbendazim (0.1%)",
                    "Use neem oil spray every 7-10 days",
                    "Remove infected leaves and destroy",
                    "Ensure proper drainage to reduce humidity",
                    "Apply fungicide at early stages"
                ],
                "prevention": [
                    "Use resistant varieties",
                    "Practice crop rotation",
                    "Avoid overhead watering",
                    "Maintain plant spacing for air circulation"
                ]
            },
            "golden_mosaic": {
                "name": "Golden Mosaic (Jute Golden Mosaic Virus)",
                "description": "Yellow mosaic patterns appear on leaves, causing stunted growth",
                "severity": "Very High",
                "treatment": [
                    "Remove infected plants immediately to prevent spread",
                    "Control whiteflies using insecticides",
                    "Use neem oil or insecticidal soap",
                    "Spray Malathion (0.05%) for whitefly control",
                    "Apply Imidacloprid at early detection"
                ],
                "prevention": [
                    "Use certified virus-free seeds",
                    "Control whitefly vector populations",
                    "Plant resistant varieties",
                    "Remove volunteer plants",
                    "Use yellow sticky traps"
                ]
            },
            "healthy": {
                "name": "Healthy Leaf",
                "description": "Leaf is green and free from any visible disease",
                "severity": "None",
                "treatment": [
                    "No treatment needed - plant is healthy"
                ],
                "prevention": [
                    "Continue regular monitoring",
                    "Maintain proper irrigation",
                    "Apply recommended fertilizers",
                    "Keep field clean from weeds"
                ]
            }
        }
    
    def predict_image(self, img_path, confidence_threshold=0.5):
        """
        Predict disease from image
        
        Args:
            img_path (str): Path to image file
            confidence_threshold (float): Minimum confidence for prediction
            
        Returns:
            dict: Prediction results with detailed analysis
        """
        logger.info(f"\nAnalyzing image: {img_path}")
        
        # Load and preprocess image
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        
        # Get results
        pred_idx = np.argmax(predictions[0])
        predicted_class = self.class_names[pred_idx]
        confidence = float(predictions[0][pred_idx])
        
        # Check confidence threshold
        if confidence < confidence_threshold:
            logger.warning(f"Low confidence prediction: {confidence:.2%}")
        
        # Get all predictions
        all_predictions = {
            self.class_names[i]: float(predictions[0][i])
            for i in range(len(self.class_names))
        }
        
        # Build result
        result = {
            'image_path': img_path,
            'predicted_disease': predicted_class,
            'confidence': confidence,
            'confidence_percentage': f"{confidence * 100:.2f}%",
            'all_predictions': all_predictions,
            'disease_info': self.disease_info[predicted_class]
        }
        
        return result
    
    def predict_from_array(self, img_array):
        """
        Predict disease from numpy array
        
        Args:
            img_array (np.ndarray): Image array (H, W, 3)
            
        Returns:
            dict: Prediction results
        """
        # Normalize if needed
        if img_array.max() > 1.0:
            img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        
        pred_idx = np.argmax(predictions[0])
        predicted_class = self.class_names[pred_idx]
        confidence = float(predictions[0][pred_idx])
        
        all_predictions = {
            self.class_names[i]: float(predictions[0][i])
            for i in range(len(self.class_names))
        }
        
        return {
            'predicted_disease': predicted_class,
            'confidence': confidence,
            'all_predictions': all_predictions,
            'disease_info': self.disease_info[predicted_class]
        }
    
    def print_prediction_report(self, result):
        """Print detailed prediction report"""
        
        logger.info("\n" + "="*70)
        logger.info("🌿 JUTE LEAF DISEASE ANALYSIS REPORT")
        logger.info("="*70)
        
        logger.info(f"\nImage: {result['image_path']}")
        logger.info(f"\n🔍 PREDICTION RESULT:")
        logger.info(f"   Disease: {result['disease_info']['name']}")
        logger.info(f"   Confidence: {result['confidence_percentage']}")
        logger.info(f"   Severity: {result['disease_info']['severity']}")
        
        logger.info(f"\n📋 DISEASE DESCRIPTION:")
        logger.info(f"   {result['disease_info']['description']}")
        
        logger.info(f"\n💊 TREATMENT RECOMMENDATIONS:")
        for i, treatment in enumerate(result['disease_info']['treatment'], 1):
            logger.info(f"   {i}. {treatment}")
        
        logger.info(f"\n🛡️  PREVENTION MEASURES:")
        for i, prevention in enumerate(result['disease_info']['prevention'], 1):
            logger.info(f"   {i}. {prevention}")
        
        logger.info(f"\n📊 ALL PREDICTIONS:")
        for disease, score in result['all_predictions'].items():
            logger.info(f"   {disease}: {score*100:.2f}%")
        
        logger.info("="*70)


def main():
    """Test prediction"""
    
    logger.info("="*70)
    logger.info("🌿 JUTE LEAF DISEASE DETECTION - PREDICTION MODULE")
    logger.info("="*70)
    
    try:
        # Initialize predictor
        predictor = DiseasePredictor(model_path='models_saved/BEST_MODEL.h5')
        
        # Test with a sample image
        test_image = "test.jpg"
        
        if Path(test_image).exists():
            result = predictor.predict_image(test_image)
            predictor.print_prediction_report(result)
        else:
            logger.warning(f"Test image not found: {test_image}")
            logger.info("To use prediction, call predict_image() with valid image path")
    
    except FileNotFoundError as e:
        logger.error(f"Error: {e}")
        logger.info("First, run main_pipeline.py to train and generate the best model")


if __name__ == "__main__":
    main()