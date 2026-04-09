"""
Data Split Utility
Handles splitting datasets into train/validation/test sets
"""

import os
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataSplitter:
    """Utility for splitting datasets into train/val/test sets"""
    
    def __init__(self, source_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
        """
        Initialize data splitter
        
        Args:
            source_dir (str): Source directory containing all class folders
            output_dir (str): Output directory for split data
            train_ratio (float): Ratio of training data
            val_ratio (float): Ratio of validation data
            test_ratio (float): Ratio of test data
            seed (int): Random seed for reproducibility
        """
        self.source_dir = source_dir
        self.output_dir = output_dir
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        
        # Validate ratios
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
            raise ValueError("Train, validation, and test ratios must sum to 1.0")
        
        # Set random seed
        np.random.seed(seed)
        
        # Create output directories
        self._create_output_directories()
    
    def _create_output_directories(self):
        """Create output directory structure"""
        splits = ['train', 'val', 'test']
        
        for split in splits:
            split_dir = os.path.join(self.output_dir, split)
            os.makedirs(split_dir, exist_ok=True)
    
    def split_data(self):
        """Split the dataset"""
        logger.info(f"Splitting data from {self.source_dir} to {self.output_dir}")
        logger.info(f"Ratios - Train: {self.train_ratio}, Val: {self.val_ratio}, Test: {self.test_ratio}")
        
        # Get class directories
        class_dirs = [d for d in os.listdir(self.source_dir) 
                     if os.path.isdir(os.path.join(self.source_dir, d))]
        
        if not class_dirs:
            raise ValueError(f"No class directories found in {self.source_dir}")
        
        logger.info(f"Found {len(class_dirs)} classes: {class_dirs}")
        
        total_files = 0
        
        # Process each class
        for class_name in class_dirs:
            class_dir = os.path.join(self.source_dir, class_name)
            files = [f for f in os.listdir(class_dir) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            if not files:
                logger.warning(f"No image files found in {class_dir}")
                continue
            
            logger.info(f"Processing class '{class_name}': {len(files)} files")
            
            # Split files
            train_files, temp_files = train_test_split(
                files, test_size=(1 - self.train_ratio), random_state=self.seed
            )
            
            val_size = self.val_ratio / (self.val_ratio + self.test_ratio)
            val_files, test_files = train_test_split(
                temp_files, test_size=(1 - val_size), random_state=self.seed
            )
            
            # Copy files to respective directories
            self._copy_files(class_name, train_files, 'train')
            self._copy_files(class_name, val_files, 'val')
            self._copy_files(class_name, test_files, 'test')
            
            total_files += len(files)
            
            logger.info(f"  Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
        
        logger.info(f"✅ Data splitting completed! Total files processed: {total_files}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def _copy_files(self, class_name, files, split):
        """Copy files to split directory"""
        source_class_dir = os.path.join(self.source_dir, class_name)
        target_class_dir = os.path.join(self.output_dir, split, class_name)
        os.makedirs(target_class_dir, exist_ok=True)
        
        for file in files:
            source_path = os.path.join(source_class_dir, file)
            target_path = os.path.join(target_class_dir, file)
            
            if not os.path.exists(target_path):
                shutil.copy2(source_path, target_path)
    
    def get_split_summary(self):
        """Get summary of the split"""
        summary = {}
        splits = ['train', 'val', 'test']
        
        for split in splits:
            split_dir = os.path.join(self.output_dir, split)
            class_dirs = [d for d in os.listdir(split_dir) 
                         if os.path.isdir(os.path.join(split_dir, d))]
            
            total_files = 0
            class_counts = {}
            
            for class_name in class_dirs:
                class_dir = os.path.join(split_dir, class_name)
                files = [f for f in os.listdir(class_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                class_counts[class_name] = len(files)
                total_files += len(files)
            
            summary[split] = {
                'total_files': total_files,
                'class_counts': class_counts
            }
        
        return summary
    
    def print_summary(self):
        """Print detailed summary of the split"""
        summary = self.get_split_summary()
        
        print("\n" + "="*60)
        print("DATA SPLIT SUMMARY")
        print("="*60)
        
        for split, data in summary.items():
            print(f"\n{split.upper()}:")
            print(f"  Total files: {data['total_files']}")
            print(f"  Class distribution:")
            for class_name, count in data['class_counts'].items():
                print(f"    {class_name}: {count} files")
        
        print("\n" + "="*60)


def create_sample_dataset(base_dir="dataset_raw", num_samples_per_class=50):
    """Create a sample dataset for testing"""
    import tempfile
    from PIL import Image
    
    classes = ['cercospora_leaf_spot', 'golden_mosaic', 'healthy']
    
    os.makedirs(base_dir, exist_ok=True)
    
    logger.info(f"Creating sample dataset at {base_dir}")
    
    for class_name in classes:
        class_dir = os.path.join(base_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        for i in range(num_samples_per_class):
            # Create a random colored image
            img = Image.new('RGB', (224, 224), 
                          color=(np.random.randint(0, 255), 
                                np.random.randint(0, 255), 
                                np.random.randint(0, 255)))
            
            filename = f"{class_name}_sample_{i:03d}.jpg"
            filepath = os.path.join(class_dir, filename)
            img.save(filepath)
        
        logger.info(f"Created {num_samples_per_class} samples for {class_name}")
    
    logger.info(f"Sample dataset created with {len(classes)} classes, {num_samples_per_class} samples each")


def main():
    """Main function for testing"""
    # Create sample dataset for testing
    create_sample_dataset("dataset_raw", num_samples_per_class=30)
    
    # Split the dataset
    splitter = DataSplitter(
        source_dir="dataset_raw",
        output_dir="dataset",
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )
    
    splitter.split_data()
    splitter.print_summary()


if __name__ == "__main__":
    main()
