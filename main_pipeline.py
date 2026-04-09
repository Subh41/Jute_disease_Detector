"""
Main Pipeline Script
Complete orchestration of the entire jute leaf disease detection system
"""

import os
import json
import logging
import time
from datetime import datetime
from data_loader import DataLoader
from models import ModelFactory, ModelCompiler
from train import MultiModelTrainer
from evaluate_models import ModelEvaluator
from visualization import Visualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class JuteLeafPipeline:
    """Complete pipeline for jute leaf disease detection"""
    
    def __init__(self, config=None):
        """
        Initialize pipeline
        
        Args:
            config (dict): Configuration parameters
        """
        # Default configuration
        self.config = config or {
            'img_size': 224,
            'batch_size': 32,
            'epochs': 100,
            'learning_rate': 0.001,
            'models': ['MobileNetV2', 'ResNet50', 'VGG16'],
            'train_dir': 'dataset/train',
            'val_dir': 'dataset/val',
            'seed': 42
        }
        
        # Create necessary directories
        self._create_directories()
        
        # Initialize components
        self.data_loader = DataLoader(
            img_size=self.config['img_size'],
            batch_size=self.config['batch_size'],
            seed=self.config['seed']
        )
        
        self.trainer = MultiModelTrainer(
            models_to_train=self.config['models'],
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            learning_rate=self.config['learning_rate'],
            img_size=self.config['img_size']
        )
        
        self.visualizer = Visualizer()
        
        logger.info("✅ Pipeline initialized successfully")
    
    def _create_directories(self):
        """Create necessary directories"""
        directories = [
            'dataset', 'dataset/train', 'dataset/val',
            'models_saved', 'checkpoints', 'logs', 'plots', 'reports'
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def run(self):
        """Run the complete pipeline"""
        start_time = time.time()
        
        logger.info("=" * 80)
        logger.info("🌿 JUTE LEAF DISEASE DETECTION - COMPLETE PIPELINE")
        logger.info("=" * 80)
        
        try:
            # Step 1: Load and prepare data
            self._step_1_load_data()
            
            # Step 2: Train all models
            self._step_2_train_models()
            
            # Step 3: Evaluate models
            self._step_3_evaluate_models()
            
            # Step 4: Generate visualizations
            self._step_4_generate_visualizations()
            
            # Step 5: Generate final report
            self._step_5_generate_final_report()
            
            total_time = time.time() - start_time
            
            logger.info("=" * 80)
            logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("=" * 80)
            logger.info(f"Total time: {total_time/60:.2f} minutes")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {str(e)}")
            return False
    
    def _step_1_load_data(self):
        """Step 1: Load and prepare data"""
        logger.info("\n📦 Step 1: Loading and preparing data...")
        
        # Check if dataset exists
        if not os.path.exists(self.config['train_dir']):
            logger.error(f"Training directory not found: {self.config['train_dir']}")
            logger.info("Creating sample dataset structure...")
            from data_loader import create_sample_dataset_structure
            create_sample_dataset_structure()
            return
        
        # Load data
        self.train_ds, self.val_ds, self.test_ds, self.class_names, self.class_weights = \
            self.data_loader.load_data_from_directories(
                train_dir=self.config['train_dir'],
                val_dir=self.config['val_dir']
            )
        
        self.num_classes = len(self.class_names)
        
        logger.info(f"✅ Data loaded successfully")
        logger.info(f"   Classes: {self.class_names}")
        logger.info(f"   Number of classes: {self.num_classes}")
    
    def _step_2_train_models(self):
        """Step 2: Train all models"""
        logger.info("\n🚀 Step 2: Training models...")
        
        self.training_results = self.trainer.train_all_models(
            train_ds=self.train_ds,
            val_ds=self.val_ds,
            class_weights=self.class_weights,
            num_classes=self.num_classes
        )
        
        # Save training summary
        self.trainer.save_training_summary('reports/training_summary.json')
        
        logger.info("✅ Model training completed")
    
    def _step_3_evaluate_models(self):
        """Step 3: Evaluate models"""
        logger.info("\n📊 Step 3: Evaluating models...")
        
        # Prepare model paths for evaluation
        model_paths = {}
        for model_name in self.config['models']:
            model_path = f'models_saved/{model_name}_epoch{self.config["epochs"]}.h5'
            if os.path.exists(model_path):
                model_paths[model_name] = model_path
            else:
                # Try alternative paths
                alt_path = f'{model_name}.h5'
                if os.path.exists(alt_path):
                    model_paths[model_name] = alt_path
        
        if not model_paths:
            logger.warning("No trained models found for evaluation")
            return
        
        # Initialize evaluator
        evaluator = ModelEvaluator(model_paths, list(self.class_names))
        
        # Load models and evaluate
        if evaluator.load_models():
            evaluator.load_validation_data(
                val_dir=self.config['val_dir'],
                img_size=self.config['img_size']
            )
            
            evaluator.evaluate_all_models()
            
            # Select and save best model
            self.best_model_name, self.best_metrics = evaluator.select_best_model()
            evaluator.save_best_model(self.best_model_name)
            
            # Generate and save report
            self.evaluation_report = evaluator.generate_comparison_report()
            evaluator.save_report(self.evaluation_report)
            
            logger.info(f"✅ Evaluation completed. Best model: {self.best_model_name}")
        else:
            logger.warning("Failed to load models for evaluation")
    
    def _step_4_generate_visualizations(self):
        """Step 4: Generate visualizations"""
        logger.info("\n🎨 Step 4: Generating visualizations...")
        
        if hasattr(self, 'training_results'):
            # Generate training history plots
            for model_name, result in self.training_results.items():
                history = result['history']
                self.visualizer.plot_training_history(history, model_name)
        
        if hasattr(self, 'evaluation_report'):
            # Generate comparison visualizations
            self.visualizer.plot_all_metrics_comparison(self.evaluation_report['models'])
            
            # Generate confusion matrices
            for model_name, metrics in self.evaluation_report['models'].items():
                if 'confusion_matrix' in metrics:
                    self.visualizer.plot_confusion_matrix(
                        metrics['confusion_matrix'],
                        list(self.class_names),
                        model_name
                    )
        
        logger.info("✅ Visualizations generated")
    
    def _step_5_generate_final_report(self):
        """Step 5: Generate final comprehensive report"""
        logger.info("\n📋 Step 5: Generating final report...")
        
        final_report = {
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'dataset_info': {
                'classes': list(self.class_names) if hasattr(self, 'class_names') else [],
                'num_classes': self.num_classes if hasattr(self, 'num_classes') else 0,
                'train_dir': self.config['train_dir'],
                'val_dir': self.config['val_dir']
            },
            'training_summary': self.trainer.get_training_summary() if hasattr(self.trainer, 'get_training_summary') else {},
            'best_model': {
                'name': self.best_model_name if hasattr(self, 'best_model_name') else 'Unknown',
                'metrics': self.best_metrics if hasattr(self, 'best_metrics') else {}
            },
            'files_generated': {
                'models': 'models_saved/',
                'checkpoints': 'checkpoints/',
                'logs': 'logs/',
                'plots': 'plots/',
                'reports': 'reports/'
            }
        }
        
        # Save final report
        with open('reports/final_report.json', 'w') as f:
            json.dump(final_report, f, indent=4)
        
        # Generate text version
        self._generate_text_report(final_report)
        
        logger.info("✅ Final report generated")
        logger.info(f"   📄 reports/final_report.json")
        logger.info(f"   📄 reports/final_report.txt")
    
    def _generate_text_report(self, report):
        """Generate human-readable text report"""
        lines = [
            "=" * 80,
            "JUTE LEAF DISEASE DETECTION - FINAL REPORT",
            "=" * 80,
            "",
            f"Generated: {report['timestamp']}",
            f"Configuration: {report['config']}",
            "",
            "=" * 80,
            "DATASET INFORMATION",
            "=" * 80,
            f"Classes: {', '.join(report['dataset_info']['classes'])}",
            f"Number of Classes: {report['dataset_info']['num_classes']}",
            f"Training Directory: {report['dataset_info']['train_dir']}",
            f"Validation Directory: {report['dataset_info']['val_dir']}",
            "",
            "=" * 80,
            "BEST MODEL",
            "=" * 80,
            f"Model: {report['best_model']['name']}",
        ]
        
        if report['best_model']['metrics']:
            metrics = report['best_model']['metrics']
            lines.extend([
                f"Accuracy: {metrics.get('accuracy', 'N/A'):.4f}",
                f"Precision: {metrics.get('precision', 'N/A'):.4f}",
                f"Recall: {metrics.get('recall', 'N/A'):.4f}",
                f"F1-Score: {metrics.get('f1_score', 'N/A'):.4f}",
            ])
        
        lines.extend([
            "",
            "=" * 80,
            "FILES GENERATED",
            "=" * 80,
            "Models: models_saved/",
            "Checkpoints: checkpoints/",
            "Logs: logs/",
            "Plots: plots/",
            "Reports: reports/",
            "",
            "=" * 80,
            "NEXT STEPS",
            "=" * 80,
            "1. Use the best model for predictions: python predict.py",
            "2. Launch web interface: streamlit run app.py",
            "3. View TensorBoard logs: tensorboard --logdir=logs/",
            "",
            "✅ Pipeline completed successfully!"
        ])
        
        with open('reports/final_report.txt', 'w') as f:
            f.write('\n'.join(lines))


def main():
    """Main entry point"""
    pipeline = JuteLeafPipeline()
    success = pipeline.run()
    
    if success:
        print("\n🎉 Pipeline completed successfully!")
        print("📊 Check 'reports/final_report.txt' for summary")
    else:
        print("\n❌ Pipeline failed. Check logs for details.")


if __name__ == "__main__":
    main()
