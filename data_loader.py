"""
Data Loading Module
Handles efficient dataset loading with tf.data API and data augmentation
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Efficient data loading with augmentation and tf.data optimization"""
    
    def __init__(self, img_size=224, batch_size=32, 
                 train_split=0.7, val_split=0.15, test_split=0.15,
                 seed=42):
        """
        Initialize data loader
        
        Args:
            img_size (int): Target image size
            batch_size (int): Batch size for training
            train_split (float): Training data split ratio
            val_split (float): Validation data split ratio
            test_split (float): Test data split ratio
            seed (int): Random seed for reproducibility
        """
        self.img_size = img_size
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.seed = seed
        
        # Set random seeds
        tf.random.set_seed(seed)
        np.random.seed(seed)
        
        # Data augmentation configuration
        self.train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=25,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.15,
            zoom_range=0.25,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        self.val_datagen = ImageDataGenerator(rescale=1./255)
        self.test_datagen = ImageDataGenerator(rescale=1./255)
    
    def load_data_from_directories(self, train_dir, val_dir=None):
        """
        Load data from separate train and validation directories
        
        Args:
            train_dir (str): Path to training directory
            val_dir (str): Path to validation directory (optional)
            
        Returns:
            tuple: (train_ds, val_ds, test_ds, class_names, class_weights)
        """
        logger.info(f"Loading data from {train_dir}")
        
        # Load training data
        train_generator = self.train_datagen.flow_from_directory(
            train_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            seed=self.seed
        )
        
        # Load validation data
        if val_dir:
            val_generator = self.val_datagen.flow_from_directory(
                val_dir,
                target_size=(self.img_size, self.img_size),
                batch_size=self.batch_size,
                class_mode='categorical',
                shuffle=False
            )
            test_ds = None
        else:
            # If no separate val directory, split from train
            train_ds, val_ds, test_ds = self._split_and_create_datasets(train_dir)
            return train_ds, val_ds, test_ds, train_generator.class_indices.keys(), self._calculate_class_weights(train_generator)
        
        class_names = list(train_generator.class_indices.keys())
        class_weights = self._calculate_class_weights(train_generator)
        
        # Create tf.data datasets for better performance
        train_ds = self._create_tf_dataset(train_generator)
        val_ds = self._create_tf_dataset(val_generator)
        
        logger.info(f"Classes found: {class_names}")
        logger.info(f"Class weights: {class_weights}")
        
        return train_ds, val_ds, test_ds, class_names, class_weights
    
    def _create_tf_dataset(self, generator):
        """Create optimized tf.data dataset from generator"""
        dataset = tf.data.Dataset.from_generator(
            lambda: generator,
            output_signature=(
                tf.TensorSpec(shape=(None, self.img_size, self.img_size, 3), dtype=tf.float32),
                tf.TensorSpec(shape=(None, len(generator.class_indices)), dtype=tf.float32)
            )
        )
        
        # Optimize performance
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        dataset = dataset.cache()
        
        return dataset
    
    def _calculate_class_weights(self, generator):
        """Calculate class weights to handle imbalance"""
        class_counts = {}
        total_samples = len(generator.classes)
        
        for class_name, class_idx in generator.class_indices.items():
            class_counts[class_idx] = np.sum(generator.classes == class_idx)
        
        class_weights = {}
        num_classes = len(generator.class_indices)
        
        for class_idx, count in class_counts.items():
            weight = total_samples / (num_classes * count)
            class_weights[class_idx] = weight
        
        logger.info(f"Class distribution: {class_counts}")
        return class_weights
    
    def get_num_classes(self, train_dir):
        """Get number of classes from directory"""
        if os.path.exists(train_dir):
            return len([d for d in os.listdir(train_dir) 
                       if os.path.isdir(os.path.join(train_dir, d))])
        return 3  # Default for jute leaf dataset
    
    def _split_and_create_datasets(self, data_dir):
        """Split data from single directory into train/val/test"""
        # This would implement directory splitting if needed
        # For now, return None as we expect separate directories
        return None, None, None


def create_sample_dataset_structure(base_dir="dataset"):
    """Create sample directory structure for the dataset"""
    classes = ['cercospora_leaf_spot', 'golden_mosaic', 'healthy']
    splits = ['train', 'val']
    
    for split in splits:
        split_dir = os.path.join(base_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        
        for class_name in classes:
            class_dir = os.path.join(split_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # Create a placeholder file to indicate structure
            placeholder = os.path.join(class_dir, '.gitkeep')
            if not os.path.exists(placeholder):
                with open(placeholder, 'w') as f:
                    f.write(f"Placeholder for {class_name} {split} images\n")
    
    logger.info(f"Dataset structure created at {base_dir}")


if __name__ == "__main__":
    # Test data loader
    loader = DataLoader(img_size=224, batch_size=32)
    
    # Create sample structure
    create_sample_dataset_structure()
    
    print("✅ Data loader module ready!")
