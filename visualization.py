"""
Visualization Module
Handles all plotting and visualization for the jute leaf disease detection system
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import json
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class Visualizer:
    """Handles all visualization tasks"""
    
    def __init__(self, output_dir='plots'):
        """
        Initialize visualizer
        
        Args:
            output_dir (str): Directory to save plots
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Color scheme
        self.colors = {
            'primary': '#2ecc71',
            'secondary': '#3498db',
            'accent': '#e74c3c',
            'warning': '#f39c12',
            'info': '#9b59b6'
        }
    
    def plot_training_history(self, history, model_name, save=True):
        """
        Plot training history curves
        
        Args:
            history: Training history object
            model_name (str): Name of the model
            save (bool): Whether to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy plot
        if 'accuracy' in history.history:
            ax1.plot(history.history['accuracy'], label='Training Accuracy', color=self.colors['primary'])
            ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', color=self.colors['secondary'])
            ax1.set_title(f'{model_name} - Accuracy')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Accuracy')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # Loss plot
        if 'loss' in history.history:
            ax2.plot(history.history['loss'], label='Training Loss', color=self.colors['accent'])
            ax2.plot(history.history['val_loss'], label='Validation Loss', color=self.colors['warning'])
            ax2.set_title(f'{model_name} - Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filename = f'{self.output_dir}/01_training_history_{model_name}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_confusion_matrix(self, cm, class_names, model_name, save=True):
        """
        Plot confusion matrix
        
        Args:
            cm (list): Confusion matrix
            class_names (list): List of class names
            model_name (str): Name of the model
            save (bool): Whether to save the plot
        """
        cm_array = np.array(cm)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_array, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Add summary statistics
        accuracy = np.trace(cm_array) / np.sum(cm_array)
        plt.text(0.5, -0.15, f'Accuracy: {accuracy:.4f}', 
                ha='center', transform=plt.gca().transAxes, fontsize=12)
        
        plt.tight_layout()
        
        if save:
            filename = f'{self.output_dir}/02_confusion_matrix_{model_name}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_all_metrics_comparison(self, models_results, save=True):
        """
        Plot comparison of all metrics across models
        
        Args:
            models_results (dict): Dictionary of model results
            save (bool): Whether to save the plot
        """
        models = list(models_results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            values = [models_results[model][metric] for model in models]
            
            # Find best model for this metric
            best_idx = np.argmax(values)
            colors = [self.colors['primary'] if j == best_idx else self.colors['secondary'] 
                     for j in range(len(models))]
            
            bars = axes[i].bar(models, values, color=colors)
            axes[i].set_title(f'{metric.replace("_", " ").title()} Comparison')
            axes[i].set_ylabel('Score')
            axes[i].set_ylim([0, 1])
            axes[i].grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            filename = f'{self.output_dir}/03_all_metrics_comparison.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison plot saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_f1_score_comparison(self, models_results, save=True):
        """
        Plot F1-score comparison with best model highlighted
        
        Args:
            models_results (dict): Dictionary of model results
            save (bool): Whether to save the plot
        """
        models = list(models_results.keys())
        f1_scores = [models_results[model]['f1_score'] for model in models]
        
        # Find best model
        best_idx = np.argmax(f1_scores)
        colors = [self.colors['primary'] if i == best_idx else self.colors['secondary'] 
                 for i in range(len(models))]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, f1_scores, color=colors)
        plt.title('F1-Score Comparison (Green = Best Model)')
        plt.ylabel('F1-Score')
        plt.ylim([0, 1])
        plt.grid(True, alpha=0.3)
        
        # Add value labels and crown for best model
        for i, (bar, score) in enumerate(zip(bars, f1_scores)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
            
            if i == best_idx:
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                        '👑', ha='center', va='bottom', fontsize=20)
        
        plt.tight_layout()
        
        if save:
            filename = f'{self.output_dir}/04_f1_score_comparison.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"F1-score comparison saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_model_complexity_comparison(self, models_info, save=True):
        """
        Plot model complexity comparison (parameters and size)
        
        Args:
            models_info (dict): Dictionary with model info
            save (bool): Whether to save the plot
        """
        models = list(models_info.keys())
        params = [models_info[model]['parameters'] for model in models]
        sizes = [models_info[model]['size_mb'] for model in models]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Parameters comparison
        bars1 = ax1.bar(models, params, color=self.colors['info'])
        ax1.set_title('Model Parameters Comparison')
        ax1.set_ylabel('Number of Parameters')
        ax1.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        ax1.grid(True, alpha=0.3)
        
        for bar, param in zip(bars1, params):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{param:,}', ha='center', va='bottom', rotation=45)
        
        # Size comparison
        bars2 = ax2.bar(models, sizes, color=self.colors['warning'])
        ax2.set_title('Model Size Comparison')
        ax2.set_ylabel('Size (MB)')
        ax2.grid(True, alpha=0.3)
        
        for bar, size in zip(bars2, sizes):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{size:.1f} MB', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save:
            filename = f'{self.output_dir}/05_model_complexity_comparison.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Model complexity comparison saved: {filename}")
        
        plt.show()
        plt.close()
    
    def plot_training_time_comparison(self, training_times, save=True):
        """
        Plot training time comparison
        
        Args:
            training_times (dict): Dictionary of training times
            save (bool): Whether to save the plot
        """
        models = list(training_times.keys())
        times = [training_times[model] for model in models]
        times_minutes = [t/60 for t in times]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, times_minutes, color=self.colors['accent'])
        plt.title('Training Time Comparison')
        plt.ylabel('Time (minutes)')
        plt.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, time_min in zip(bars, times_minutes):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{time_min:.1f} min', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save:
            filename = f'{self.output_dir}/06_training_time_comparison.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Training time comparison saved: {filename}")
        
        plt.show()
        plt.close()
    
    def create_summary_dashboard(self, models_results, training_times=None, save=True):
        """
        Create a comprehensive summary dashboard
        
        Args:
            models_results (dict): Dictionary of model results
            training_times (dict): Dictionary of training times
            save (bool): Whether to save the plot
        """
        models = list(models_results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig = plt.figure(figsize=(20, 12))
        
        # Create grid layout
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Main metrics comparison (top, spanning 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        x = np.arange(len(models))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [models_results[model][metric] for model in models]
            ax1.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
        
        ax1.set_xlabel('Models')
        ax1.set_ylabel('Score')
        ax1.set_title('Complete Metrics Comparison')
        ax1.set_xticks(x + width * 1.5)
        ax1.set_xticklabels(models)
        ax1.legend()
        ax1.set_ylim([0, 1])
        ax1.grid(True, alpha=0.3)
        
        # 2. F1-Score highlight (top right)
        ax2 = fig.add_subplot(gs[0, 2])
        f1_scores = [models_results[model]['f1_score'] for model in models]
        best_idx = np.argmax(f1_scores)
        colors = [self.colors['primary'] if i == best_idx else self.colors['secondary'] 
                 for i in range(len(models))]
        
        bars = ax2.bar(models, f1_scores, color=colors)
        ax2.set_title('F1-Score (Best = Green)')
        ax2.set_ylabel('F1-Score')
        ax2.set_ylim([0, 1])
        
        for bar, score in zip(bars, f1_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Individual metric radar-style plots
        positions = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Best Model', 'Training Time']
        
        for i, (pos, label) in enumerate(zip(positions, metric_labels)):
            ax = fig.add_subplot(gs[pos[0], pos[1]])
            
            if label == 'Best Model':
                # Show best model info
                best_model = models[best_idx]
                best_score = f1_scores[best_idx]
                ax.text(0.5, 0.7, f'🏆 {best_model}', ha='center', va='center', 
                       fontsize=14, fontweight='bold', transform=ax.transAxes)
                ax.text(0.5, 0.3, f'F1: {best_score:.4f}', ha='center', va='center', 
                       fontsize=12, transform=ax.transAxes)
                ax.set_title('Best Model')
                ax.axis('off')
                
            elif label == 'Training Time' and training_times:
                # Training time bar chart
                times = [training_times[model]/60 for model in models]
                ax.bar(models, times, color=self.colors['warning'])
                ax.set_title('Training Time (min)')
                ax.set_ylabel('Minutes')
                
            else:
                # Individual metric comparison
                metric_key = label.lower().replace(' ', '_')
                if metric_key in metrics:
                    values = [models_results[model][metric_key] for model in models]
                    bars = ax.bar(models, values, color=self.colors['info'])
                    ax.set_title(label)
                    ax.set_ylabel('Score')
                    ax.set_ylim([0, 1])
                    
                    for bar, val in zip(bars, values):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.suptitle('Jute Leaf Disease Detection - Model Comparison Dashboard', 
                    fontsize=16, fontweight='bold')
        
        if save:
            filename = f'{self.output_dir}/00_summary_dashboard.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Summary dashboard saved: {filename}")
        
        plt.show()
        plt.close()


def create_model_info():
    """Create model information for complexity comparison"""
    return {
        'MobileNetV2': {
            'parameters': 3500000,
            'size_mb': 13.0
        },
        'ResNet50': {
            'parameters': 23600000,
            'size_mb': 90.0
        },
        'VGG16': {
            'parameters': 14700000,
            'size_mb': 55.0
        }
    }


if __name__ == "__main__":
    # Test visualizer with sample data
    visualizer = Visualizer()
    
    # Sample data
    sample_results = {
        'MobileNetV2': {'accuracy': 0.92, 'precision': 0.91, 'recall': 0.92, 'f1_score': 0.915},
        'ResNet50': {'accuracy': 0.94, 'precision': 0.94, 'recall': 0.94, 'f1_score': 0.94},
        'VGG16': {'accuracy': 0.93, 'precision': 0.93, 'recall': 0.93, 'f1_score': 0.93}
    }
    
    sample_times = {
        'MobileNetV2': 1200,
        'ResNet50': 1800,
        'VGG16': 2400
    }
    
    # Test plots
    visualizer.plot_all_metrics_comparison(sample_results)
    visualizer.plot_f1_score_comparison(sample_results)
    visualizer.plot_training_time_comparison(sample_times)
    visualizer.create_summary_dashboard(sample_results, sample_times)
    
    print("✅ Visualization module test completed!")
