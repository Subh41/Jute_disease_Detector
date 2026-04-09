"""
Enhanced Training Module
Handles multi-model training with callbacks, learning rate scheduling, and early stopping
"""

import os
import json
import time
import logging
import numpy as np
import tensorflow as tf
from datetime import datetime
from data_loader import DataLoader
from models import ModelFactory, ModelCompiler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultiModelTrainer:
    """Train multiple models with comprehensive tracking and evaluation"""
    
    def __init__(self, 
                 models_to_train=['MobileNetV2', 'ResNet50', 'VGG16'],
                 epochs=100,
                 batch_size=32,
                 learning_rate=0.001,
                 img_size=224):
        """
        Initialize trainer
        
        Args:
            models_to_train (list): List of model names to train
            epochs (int): Number of epochs
            batch_size (int): Batch size
            learning_rate (float): Initial learning rate
            img_size (int): Image size
        """
        self.models_to_train = models_to_train
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.img_size = img_size
        
        self.trained_models = {}
        self.training_histories = {}
        self.training_times = {}
        
        # Create necessary directories
        os.makedirs('checkpoints', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        os.makedirs('models_saved', exist_ok=True)
    
    def train_all_models(self, train_ds, val_ds, class_weights, num_classes):
        """
        Train all models in the list
        
        Args:
            train_ds: Training dataset
            val_ds: Validation dataset
            class_weights: Dictionary of class weights
            num_classes: Number of classes
            
        Returns:
            dict: Dictionary with trained models and histories
        """
        results = {}
        
        for model_name in self.models_to_train:
            logger.info(f"\n{'='*60}")
            logger.info(f"🚀 Training {model_name}...")
            logger.info(f"{'='*60}")
            
            # Create model
            model = self._create_model(model_name, num_classes)
            
            # Compile model
            model = ModelCompiler.compile_model(model, self.learning_rate)
            
            # Get callbacks
            callbacks = ModelCompiler.get_callbacks(model_name)
            
            # Train model
            start_time = time.time()
            
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=self.epochs,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=1
            )
            
            training_time = time.time() - start_time
            
            # Store results
            self.trained_models[model_name] = model
            self.training_histories[model_name] = history
            self.training_times[model_name] = training_time
            
            results[model_name] = {
                'model': model,
                'history': history,
                'training_time': training_time
            }
            
            # Save model
            model_path = f'models_saved/{model_name}_epoch{self.epochs}.h5'
            model.save(model_path)
            logger.info(f"✅ {model_name} saved to {model_path}")
            logger.info(f"⏱️  Training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
        
        return results
    
    def _create_model(self, model_name, num_classes):
        """Create specific model by name"""
        if model_name == 'MobileNetV2':
            return ModelFactory.create_mobilenetv2(num_classes, self.img_size)
        elif model_name == 'ResNet50':
            return ModelFactory.create_resnet50(num_classes, self.img_size)
        elif model_name == 'VGG16':
            return ModelFactory.create_vgg16(num_classes, self.img_size)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def get_training_summary(self):
        """Generate training summary"""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'models_trained': self.models_to_train,
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'training_times': self.training_times,
            'total_training_time': sum(self.training_times.values())
        }
        return summary
    
    def save_training_summary(self, filepath='training_summary.json'):
        """Save training summary to JSON"""
        summary = self.get_training_summary()
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=4)
        logger.info(f"✅ Training summary saved to {filepath}")


class CosineDecayScheduler(tf.keras.callbacks.Callback):
    """Custom learning rate scheduler with cosine decay"""
    
    def __init__(self, initial_lr, epochs):
        super().__init__()
        self.initial_lr = initial_lr
        self.epochs = epochs
    
    def on_epoch_begin(self, epoch, logs=None):
        # Cosine decay: lr = initial_lr * (1 + cos(pi * epoch / epochs)) / 2
        cosine_decayed = 0.5 * (1 + np.cos(np.pi * epoch / self.epochs))
        lr = self.initial_lr * cosine_decayed
        tf.keras.backend.set_value(self.model.optimizer.learning_rate, lr)
        
        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch}: Learning rate = {lr:.2e}")


def main():
    """Main training pipeline"""
    
    logger.info("=" * 70)
    logger.info("🌿 JUTE LEAF DISEASE DETECTION - MULTI-MODEL TRAINING SYSTEM")
    logger.info("=" * 70)
    
    # Configuration
    IMG_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 0.001
    TRAIN_DIR = "dataset/train"
    VAL_DIR = "dataset/val"
    
    # Step 1: Load data
    logger.info("\n📦 Step 1: Loading dataset...")
    loader = DataLoader(
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        seed=42
    )
    
    train_ds, val_ds, test_ds, class_names, class_weights = loader.load_data_from_directories(
        train_dir=TRAIN_DIR,
        val_dir=VAL_DIR
    )
    
    num_classes = loader.get_num_classes()
    
    # Step 2: Initialize trainer
    logger.info("\n🔧 Step 2: Initializing trainer...")
    trainer = MultiModelTrainer(
        models_to_train=['MobileNetV2', 'ResNet50', 'VGG16'],
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        img_size=IMG_SIZE
    )
    
    # Step 3: Train all models
    logger.info("\n🚀 Step 3: Training models...")
    results = trainer.train_all_models(
        train_ds=train_ds,
        val_ds=val_ds,
        class_weights=class_weights,
        num_classes=num_classes
    )
    
    # Step 4: Save training summary
    logger.info("\n💾 Step 4: Saving training summary...")
    trainer.save_training_summary()
    
    # Step 5: Print summary
    logger.info("\n" + "=" * 70)
    logger.info("✅ TRAINING COMPLETED SUCCESSFULLY!")
    logger.info("=" * 70)
    
    summary = trainer.get_training_summary()
    logger.info(f"\nModels trained: {', '.join(summary['models_trained'])}")
    logger.info(f"Total training time: {summary['total_training_time']/60:.2f} minutes")
    
    for model_name, training_time in summary['training_times'].items():
        logger.info(f"  - {model_name}: {training_time/60:.2f} minutes")
    
    logger.info(f"\nModels saved in: models_saved/")
    logger.info(f"Checkpoints saved in: checkpoints/")
    logger.info(f"TensorBoard logs in: logs/")


if __name__ == "__main__":
    main()