"""
Multi-Model Architecture Module
Implements MobileNetV2, ResNet50, and VGG16 with transfer learning
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, ResNet50, VGG16
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelFactory:
    """Factory for creating CNN models with transfer learning"""
    
    @staticmethod
    def create_mobilenetv2(num_classes, img_size=224, freeze_base=True, dropout_rate=0.3):
        """
        Create MobileNetV2 model with transfer learning
        
        Args:
            num_classes (int): Number of output classes
            img_size (int): Input image size
            freeze_base (bool): Whether to freeze base model layers
            dropout_rate (float): Dropout rate
            
        Returns:
            keras.Model: Compiled model
        """
        logger.info("🔨 Building MobileNetV2 model...")
        
        # Load pretrained base model
        base_model = MobileNetV2(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model if specified
        base_model.trainable = not freeze_base
        
        # Build custom head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.name = 'MobileNetV2'
        return model
    
    @staticmethod
    def create_resnet50(num_classes, img_size=224, freeze_base=True, dropout_rate=0.3):
        """
        Create ResNet50 model with transfer learning
        
        Args:
            num_classes (int): Number of output classes
            img_size (int): Input image size
            freeze_base (bool): Whether to freeze base model layers
            dropout_rate (float): Dropout rate
            
        Returns:
            keras.Model: Compiled model
        """
        logger.info("🔨 Building ResNet50 model...")
        
        # Load pretrained base model
        base_model = ResNet50(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model if specified
        base_model.trainable = not freeze_base
        
        # Build custom head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate * 0.5),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.name = 'ResNet50'
        return model
    
    @staticmethod
    def create_vgg16(num_classes, img_size=224, freeze_base=True, dropout_rate=0.3):
        """
        Create VGG16 model with transfer learning
        
        Args:
            num_classes (int): Number of output classes
            img_size (int): Input image size
            freeze_base (bool): Whether to freeze base model layers
            dropout_rate (float): Dropout rate
            
        Returns:
            keras.Model: Compiled model
        """
        logger.info("🔨 Building VGG16 model...")
        
        # Load pretrained base model
        base_model = VGG16(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model if specified
        base_model.trainable = not freeze_base
        
        # Build custom head
        model = models.Sequential([
            base_model,
            layers.Flatten(),
            layers.Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate * 0.5),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.name = 'VGG16'
        return model
    
    @staticmethod
    def create_ensemble_model(models_list, num_classes):
        """
        Create ensemble model that combines multiple models
        
        Args:
            models_list (list): List of compiled models
            num_classes (int): Number of classes
            
        Returns:
            keras.Model: Ensemble model
        """
        logger.info("🔨 Building Ensemble model...")
        
        if not models_list:
            raise ValueError("models_list cannot be empty")
        
        # Get input shape from first model
        input_shape = models_list[0].input_shape[1:]
        
        inputs = layers.Input(shape=input_shape)
        
        # Get outputs from all models
        outputs = [model(inputs) for model in models_list]
        
        # Average the predictions
        averaged = layers.Average()(outputs)
        
        ensemble_model = models.Model(inputs=inputs, outputs=averaged, name='Ensemble')
        return ensemble_model


class ModelCompiler:
    """Helper class for compiling models with optimizers and loss functions"""
    
    @staticmethod
    def compile_model(model, learning_rate=0.001, loss='categorical_crossentropy'):
        """
        Compile model with appropriate optimizer and metrics
        
        Args:
            model (keras.Model): Model to compile
            learning_rate (float): Learning rate for optimizer
            loss (str): Loss function
            
        Returns:
            keras.Model: Compiled model
        """
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
            ]
        )
        
        return model
    
    @staticmethod
    def get_callbacks(model_name, patience=15, reduce_lr_patience=5):
        """
        Create callbacks for training
        
        Args:
            model_name (str): Name of the model
            patience (int): Patience for early stopping
            reduce_lr_patience (int): Patience for learning rate reduction
            
        Returns:
            list: List of callbacks
        """
        callbacks = [
            # Early stopping
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Learning rate scheduling
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=reduce_lr_patience,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Model checkpointing
            tf.keras.callbacks.ModelCheckpoint(
                f'checkpoints/{model_name}_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=0
            ),
            
            # TensorBoard logging
            tf.keras.callbacks.TensorBoard(
                log_dir=f'logs/{model_name}',
                histogram_freq=1,
                update_freq='epoch'
            )
        ]
        
        return callbacks


if __name__ == "__main__":
    # Test model creation
    num_classes = 3
    
    mobilenetv2 = ModelFactory.create_mobilenetv2(num_classes)
    resnet50 = ModelFactory.create_resnet50(num_classes)
    vgg16 = ModelFactory.create_vgg16(num_classes)
    
    print("\n✅ MobileNetV2 Summary:")
    print(f"Parameters: {mobilenetv2.count_params():,}")
    
    print("\n✅ ResNet50 Summary:")
    print(f"Parameters: {resnet50.count_params():,}")
    
    print("\n✅ VGG16 Summary:")
    print(f"Parameters: {vgg16.count_params():,}")
    
    # Compile and test
    ModelCompiler.compile_model(mobilenetv2)
    print("\n✅ Models created and compiled successfully!")
