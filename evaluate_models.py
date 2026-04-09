"""
Model Evaluation and Selection Script
Compares all 3 trained models and selects the best one
"""

import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class ModelEvaluator:
    """Evaluate and compare trained models"""
    
    def __init__(self, model_paths, class_names=['cercospora_leaf_spot', 'golden_mosaic', 'healthy']):
        self.model_paths = model_paths  # Dict: {'MobileNetV2': 'path/to/model.h5', ...}
        self.class_names = class_names
        self.models = {}
        self.results = {}
        self.val_images = None
        self.val_labels = None
        
    def load_models(self):
        """Load all trained models"""
        print("[INFO] Loading models...")
        for name, path in self.model_paths.items():
            if os.path.exists(path):
                self.models[name] = tf.keras.models.load_model(path)
                print(f"[OK] {name} loaded")
            else:
                print(f"[ERROR] {name} not found at {path}")
        return len(self.models) == len(self.model_paths)
    
    def load_validation_data(self, val_dir='dataset/val', img_size=224):
        """Load validation dataset"""
        print(f"\n[INFO] Loading validation data from {val_dir}...")
        
        val_datagen = ImageDataGenerator(rescale=1./255)
        val_generator = val_datagen.flow_from_directory(
            val_dir,
            target_size=(img_size, img_size),
            batch_size=32,
            class_mode='categorical',
            shuffle=False
        )
        
        # Get all validation data efficiently
        val_images, val_labels = [], []
        total_batches = len(val_generator)
        
        for i in range(total_batches):
            batch_x, batch_y = val_generator[i]
            val_images.extend(batch_x)
            val_labels.extend(batch_y)
        
        self.val_images = np.array(val_images)
        self.val_labels = np.array(val_labels)
        print(f"[OK] Loaded {len(self.val_images)} validation images")
        return True
    
    def evaluate_model(self, model_name, model):
        """Evaluate single model"""
        print(f"\n📊 Evaluating {model_name}...")
        
        # Predictions
        predictions = model.predict(self.val_images, verbose=0)
        pred_labels = np.argmax(predictions, axis=1)
        true_labels = np.argmax(self.val_labels, axis=1)
        
        # Metrics
        accuracy = accuracy_score(true_labels, pred_labels)
        precision = precision_score(true_labels, pred_labels, average='weighted', zero_division=0)
        recall = recall_score(true_labels, pred_labels, average='weighted', zero_division=0)
        f1 = f1_score(true_labels, pred_labels, average='weighted', zero_division=0)
        
        # Store results
        self.results[model_name] = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'predictions': pred_labels.tolist(),
            'true_labels': true_labels.tolist(),
            'confusion_matrix': confusion_matrix(true_labels, pred_labels).tolist()
        }
        
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        return self.results[model_name]
    
    def evaluate_all_models(self):
        """Evaluate all models"""
        print("\n" + "="*70)
        print("EVALUATING ALL MODELS")
        print("="*70)
        
        for model_name, model in self.models.items():
            self.evaluate_model(model_name, model)
        
        return self.results
    
    def select_best_model(self):
        """Select best model based on F1-score"""
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['f1_score'])
        best_metrics = self.results[best_model_name]
        
        print("\n" + "="*70)
        print(f"🏆 BEST MODEL: {best_model_name}")
        print("="*70)
        print(f"Accuracy:  {best_metrics['accuracy']:.4f}")
        print(f"Precision: {best_metrics['precision']:.4f}")
        print(f"Recall:    {best_metrics['recall']:.4f}")
        print(f"F1-Score:  {best_metrics['f1_score']:.4f}")
        
        return best_model_name, best_metrics
    
    def save_best_model(self, best_model_name, output_path='models_saved/BEST_MODEL.h5'):
        """Save best model"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        best_model = self.models[best_model_name]
        best_model.save(output_path)
        print(f"\n[OK] Best model saved to {output_path}")
    
    def generate_comparison_report(self):
        """Generate comparison report"""
        print("\n" + "="*70)
        print("MODEL COMPARISON REPORT")
        print("="*70)
        
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'models': self.results,
            'best_model': max(self.results.keys(), 
                             key=lambda x: self.results[x]['f1_score']),
            'ranking': sorted(self.results.items(), 
                            key=lambda x: x[1]['f1_score'], 
                            reverse=True)
        }
        
        print("\n📊 MODEL RANKING (by F1-Score):")
        for idx, (name, metrics) in enumerate(report_data['ranking'], 1):
            print(f"\n{idx}. {name}")
            print(f"   F1-Score:  {metrics['f1_score']:.4f}")
            print(f"   Accuracy:  {metrics['accuracy']:.4f}")
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall:    {metrics['recall']:.4f}")
        
        return report_data
    
    def save_report(self, report_data, output_path='reports/comparison_report.json'):
        """Save report to JSON"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(report_data, f, indent=4)
        print(f"\n[OK] Report saved to {output_path}")
    
    def generate_visualizations(self, output_dir='plots'):
        """Generate comparison visualizations"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n🎨 Generating visualizations...")
        
        # 1. Metrics Comparison Bar Chart
        plt.figure(figsize=(12, 6))
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        x = np.arange(len(self.models))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [self.results[name][metric] for name in self.models.keys()]
            plt.bar(x + i*width, values, width, label=metric.capitalize())
        
        plt.xlabel('Models')
        plt.ylabel('Score')
        plt.title('Model Performance Comparison')
        plt.xticks(x + width*1.5, self.models.keys())
        plt.legend()
        plt.ylim([0, 1])
        plt.tight_layout()
        plt.savefig(f'{output_dir}/01_metrics_comparison.png', dpi=300)
        plt.close()
        print("[OK] Metrics comparison saved")
        
        # 2. F1-Score Comparison
        plt.figure(figsize=(10, 6))
        f1_scores = [self.results[name]['f1_score'] for name in self.models.keys()]
        colors = ['green' if score == max(f1_scores) else 'skyblue' for score in f1_scores]
        plt.bar(self.models.keys(), f1_scores, color=colors)
        plt.ylabel('F1-Score')
        plt.title('F1-Score Comparison (Green = Best)')
        plt.ylim([0, 1])
        for i, v in enumerate(f1_scores):
            plt.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/02_f1_score_comparison.png', dpi=300)
        plt.close()
        print("[OK] F1-score comparison saved")
        
        # 3. Confusion Matrices
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for idx, (name, metrics) in enumerate(self.results.items()):
            cm = np.array(metrics['confusion_matrix'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=self.class_names, yticklabels=self.class_names)
            axes[idx].set_title(f'{name}')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/03_confusion_matrices.png', dpi=300)
        plt.close()
        print("[OK] Confusion matrices saved")
        
        # 4. Summary Statistics Table
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = []
        for name in self.models.keys():
            metrics = self.results[name]
            table_data.append([
                name,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1_score']:.4f}"
            ])
        
        table = ax.table(cellText=table_data,
                        colLabels=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
                        cellLoc='center',
                        loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        plt.savefig(f'{output_dir}/04_summary_table.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("[OK] Summary table saved")


def main():
    """Main evaluation pipeline"""
    
    print("\n" + "="*70)
    print("[JUTE LEAF DISEASE] Model Evaluation Starting...")
    print("="*70)
    
    # Model paths - check multiple possible locations
    model_paths = {}
    possible_paths = [
        ('MobileNetV2', ['MobileNetV2.h5', 'models_saved/MobileNetV2_epoch100.h5']),
        ('ResNet50', ['ResNet50.h5', 'models_saved/ResNet50_epoch100.h5']),
        ('VGG16', ['VGG16.h5', 'models_saved/VGG16_epoch100.h5'])
    ]
    
    for model_name, path_options in possible_paths:
        for path in path_options:
            if os.path.exists(path):
                model_paths[model_name] = path
                break
        if model_name not in model_paths:
            logger.warning(f"No model file found for {model_name}")
    
    # Initialize evaluator
    evaluator = ModelEvaluator(model_paths)
    
    # Load models
    if not evaluator.load_models():
        print("[ERROR] Failed to load models")
        return
    
    # Load validation data
    if not evaluator.load_validation_data():
        print("[ERROR] Failed to load validation data")
        return
    
    # Evaluate all models
    evaluator.evaluate_all_models()
    
    # Select best model
    best_model_name, best_metrics = evaluator.select_best_model()
    
    # Save best model
    evaluator.save_best_model(best_model_name)
    
    # Generate report
    report = evaluator.generate_comparison_report()
    evaluator.save_report(report)
    
    # Generate visualizations
    evaluator.generate_visualizations()
    
    print("\n" + "="*70)
    print("[SUCCESS] EVALUATION COMPLETE!")
    print("="*70)
    print(f"\nResults saved in:")
    print(f"   - models_saved/BEST_MODEL.h5")
    print(f"   - reports/comparison_report.json")
    print(f"   - plots/")
    
    return evaluator


if __name__ == "__main__":
    evaluator = main()
