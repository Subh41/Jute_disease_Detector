"""
Streamlit Web Interface for Jute Leaf Disease Detection
Upload images and get predictions from the best model
"""

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="🌿 Jute Leaf Disease Detection",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 20px;
    }
    .stButton > button {
        width: 100%;
        padding: 15px;
        font-size: 16px;
        border-radius: 10px;
    }
    .metric-box {
        background-color: #f0f0f0;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

class JuteLeafPredictor:
    """Load and use trained models for predictions"""
    
    def __init__(self, model_path='models_saved/BEST_MODEL.h5', 
                 class_names=['cercospora_leaf_spot', 'golden_mosaic', 'healthy']):
        self.model_path = model_path
        self.class_names = class_names
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load trained model"""
        if os.path.exists(self.model_path):
            self.model = tf.keras.models.load_model(self.model_path)
            st.success("✅ Model loaded successfully")
        else:
            st.error(f"❌ Model not found at {self.model_path}")
    
    def predict(self, image, img_size=224):
        """Make prediction on image"""
        if self.model is None:
            return None
        
        # Resize image
        image_resized = image.resize((img_size, img_size))
        img_array = np.array(image_resized) / 255.0
        
        # Add batch dimension
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = self.model.predict(img_batch, verbose=0)[0]
        
        # Get class and confidence
        class_idx = np.argmax(predictions)
        confidence = predictions[class_idx]
        class_name = self.class_names[class_idx]
        
        return {
            'class': class_name,
            'confidence': float(confidence),
            'all_predictions': {
                self.class_names[i]: float(predictions[i]) 
                for i in range(len(self.class_names))
            }
        }


@st.cache_resource
def load_predictor():
    """Load model once"""
    return JuteLeafPredictor()


def show_home():
    """Home page"""
    st.title("🌿 Jute Leaf Disease Detection System")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Welcome! 👋
        
        This system helps detect diseases in jute leaves using advanced deep learning.
        
        **Detectable Diseases:**
        - 🔴 **Cercospora Leaf Spot** - Fungal disease causing leaf spots
        - 🟡 **Golden Mosaic** - Viral disease causing yellow mottling
        - 🟢 **Healthy** - No disease detected
        
        **Features:**
        - ✅ Real-time predictions
        - ✅ High accuracy model
        - ✅ Confidence scores
        - ✅ Model comparison
        """)
    
    with col2:
        st.image("https://via.placeholder.com/300", caption="Jute Plant")


def show_predict():
    """Prediction page"""
    st.title("🔍 Make Predictions")
    
    predictor = load_predictor()
    
    if predictor.model is None:
        st.error("❌ Model not loaded. Please check the model path.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Image")
        
        # Image upload
        uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Make prediction
            if st.button("🔮 Predict Disease", key="predict_button"):
                with st.spinner("Analyzing image..."):
                    result = predictor.predict(image)
                    
                    if result:
                        st.session_state.last_result = result
    
    with col2:
        st.subheader("Prediction Result")
        
        if 'last_result' in st.session_state:
            result = st.session_state.last_result
            
            # Display main prediction
            st.success(f"**Detected Disease:** {result['class'].upper()}")
            st.metric("Confidence", f"{result['confidence']*100:.2f}%")
            
            # Display all predictions
            st.subheader("All Predictions")
            for disease, confidence in result['all_predictions'].items():
                col_disease, col_confidence = st.columns([2, 1])
                with col_disease:
                    st.write(disease.replace('_', ' ').title())
                with col_confidence:
                    st.metric("", f"{confidence*100:.2f}%")
            
            # Visualization
            fig, ax = plt.subplots(figsize=(10, 6))
            diseases = list(result['all_predictions'].keys())
            confidences = list(result['all_predictions'].values())
            colors = ['green' if disease == result['class'] else 'skyblue' for disease in diseases]
            
            ax.barh(diseases, confidences, color=colors)
            ax.set_xlabel('Confidence')
            ax.set_title('Disease Prediction Confidence')
            ax.set_xlim([0, 1])
            
            for i, v in enumerate(confidences):
                ax.text(v + 0.02, i, f'{v*100:.2f}%', va='center')
            
            st.pyplot(fig)
            plt.close()


def show_evaluation():
    """Model evaluation and results page"""
    st.title("📊 Model Evaluation & Results")
    
    tab1, tab2, tab3, tab4 = st.tabs(["All Models", "Best Model", "Model Comparison", "Reports"])
    
    report_path = 'reports/comparison_report.json'
    
    if not os.path.exists(report_path):
        st.error("❌ No evaluation report found. Run 'python evaluate_models.py' first.")
        return
    
    with open(report_path, 'r') as f:
        report = json.load(f)
    
    best_model = report['best_model']
    
    # TAB 1: ALL MODELS OUTPUT
    with tab1:
        st.subheader("📊 All Models Performance Output")
        
        models_list = sorted(report['models'].keys())
        
        for idx, model_name in enumerate(models_list):
            metrics = report['models'][model_name]
            
            # Create visual separation
            if idx > 0:
                st.markdown("---")
            
            # Model card header
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.subheader(f"🤖 {model_name}")
            with col2:
                if model_name == best_model:
                    st.success("🏆 BEST MODEL")
                else:
                    st.info("")
            
            # Metrics display
            met_col1, met_col2, met_col3, met_col4 = st.columns(4)
            
            with met_col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            with met_col2:
                st.metric("Precision", f"{metrics['precision']:.4f}")
            with met_col3:
                st.metric("Recall", f"{metrics['recall']:.4f}")
            with met_col4:
                st.metric("F1-Score", f"{metrics['f1_score']:.4f}")
            
            # Confusion Matrix
            if 'confusion_matrix' in metrics:
                st.write("**Confusion Matrix:**")
                cm = np.array(metrics['confusion_matrix'])
                
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                           xticklabels=['Cercospora', 'Golden Mosaic', 'Healthy'],
                           yticklabels=['Cercospora', 'Golden Mosaic', 'Healthy'])
                ax.set_ylabel('True Label')
                ax.set_xlabel('Predicted Label')
                ax.set_title(f'{model_name} - Confusion Matrix')
                st.pyplot(fig)
                plt.close()
    
    # TAB 2: BEST MODEL ONLY
    with tab2:
        st.subheader(f"🏆 Best Model: {best_model}")
        
        best_metrics = report['models'][best_model]
        
        # Highlight metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{best_metrics['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{best_metrics['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{best_metrics['recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{best_metrics['f1_score']:.4f}")
        
        st.markdown("---")
        
        # Best model confusion matrix
        if 'confusion_matrix' in best_metrics:
            st.subheader("Confusion Matrix")
            cm = np.array(best_metrics['confusion_matrix'])
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,
                       xticklabels=['Cercospora', 'Golden Mosaic', 'Healthy'],
                       yticklabels=['Cercospora', 'Golden Mosaic', 'Healthy'])
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')
            st.pyplot(fig)
            plt.close()
        
        # Recommendation
        st.markdown("---")
        st.subheader("📋 Recommendation")
        st.success(f"✅ **{best_model}** is selected as the best model for production deployment based on highest F1-Score ({best_metrics['f1_score']:.4f})")
    
    # TAB 3: MODEL COMPARISON
    with tab3:
        st.subheader("📈 Model Performance Comparison")
        
        # Get data for visualization
        models = list(report['models'].keys())
        metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Metrics Comparison Chart**")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            x = np.arange(len(models))
            width = 0.2
            
            for i, metric in enumerate(metrics_to_compare):
                values = [report['models'][model][metric] for model in models]
                ax.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
            
            ax.set_xlabel('Models')
            ax.set_ylabel('Score')
            ax.set_title('All Metrics Comparison')
            ax.set_xticks(x + width * 1.5)
            ax.set_xticklabels(models)
            ax.legend()
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.write("**F1-Score Comparison**")
            
            f1_scores = [report['models'][model]['f1_score'] for model in models]
            colors = ['#2ecc71' if model == best_model else '#3498db' for model in models]
            
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(models, f1_scores, color=colors)
            ax.set_ylabel('F1-Score')
            ax.set_title('F1-Score by Model (Green = Best)')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            
            for i, (bar, v) in enumerate(zip(bars, f1_scores)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                       f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
            
            st.pyplot(fig)
            plt.close()
        
        # Summary table
        st.write("**Complete Comparison Table**")
        
        summary_data = []
        for model_name in models:
            metrics = report['models'][model_name]
            summary_data.append({
                'Model': model_name,
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1_score']:.4f}",
                'Rank': "🥇 1st (Best)" if model_name == best_model else "2nd" if models.index(model_name) == 1 else "3rd"
            })
        
        st.dataframe(summary_data, use_container_width=True)
    
    # TAB 4: REPORTS (BEST MODEL ONLY)
    with tab4:
        st.subheader("📄 Download Reports (Best Model Only)")
        
        st.info(f"Reports contain results for the best model: **{best_model}**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📋 Generate Text Report", key="gen_text"):
                report_text = generate_best_model_report(report, best_model)
                st.download_button(
                    label="Download Text Report",
                    data=report_text,
                    file_name="best_model_report.txt",
                    mime="text/plain"
                )
        
        with col2:
            if st.button("📊 Generate CSV Report", key="gen_csv"):
                csv_data = generate_best_model_csv(report, best_model)
                st.download_button(
                    label="Download CSV Report",
                    data=csv_data,
                    file_name="best_model_metrics.csv",
                    mime="text/csv"
                )
        
        st.markdown("---")
        
        # Display best model data only
        st.subheader(f"Best Model Data ({best_model})")
        best_model_data = {
            'model_name': best_model,
            'metrics': report['models'][best_model],
            'evaluation_date': report.get('evaluation_date', 'Unknown'),
            'note': 'This model has been selected for production deployment'
        }
        st.json(best_model_data)


def generate_text_report(report):
    """Generate text report - BEST MODEL ONLY"""
    best_model = report['best_model']
    best_metrics = report['models'][best_model]
    
    lines = [
        "=" * 80,
        "JUTE LEAF DISEASE DETECTION - BEST MODEL REPORT",
        "=" * 80,
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Best Model: {best_model}",
        f"Selection Criterion: Highest F1-Score",
        "",
        "=" * 80,
        "PERFORMANCE METRICS",
        "=" * 80,
        "",
        f"Accuracy:  {best_metrics['accuracy']:.4f}",
        f"Precision: {best_metrics['precision']:.4f}",
        f"Recall:    {best_metrics['recall']:.4f}",
        f"F1-Score:  {best_metrics['f1_score']:.4f}",
        "",
        "=" * 80,
        "CONFUSION MATRIX",
        "=" * 80,
        "",
    ]
    
    if 'confusion_matrix' in best_metrics:
        cm = best_metrics['confusion_matrix']
        lines.extend([
            "                 Cercospora  Golden Mosaic  Healthy",
            f"Cercospora       {cm[0][0]:6d}        {cm[0][1]:6d}      {cm[0][2]:6d}",
            f"Golden Mosaic    {cm[1][0]:6d}        {cm[1][1]:6d}      {cm[1][2]:6d}",
            f"Healthy          {cm[2][0]:6d}        {cm[2][1]:6d}      {cm[2][2]:6d}",
            "",
        ])
    
    lines.extend([
        "=" * 80,
        "RECOMMENDATION",
        "=" * 80,
        f"Deploy {best_model} to production",
        f"This model achieved F1-Score of {best_metrics['f1_score']:.4f}",
        f"Location: models_saved/BEST_MODEL.h5",
        "",
    ])
    
    return "\n".join(lines)


def generate_best_model_report(report, best_model):
    """Generate text report for BEST MODEL ONLY"""
    return generate_text_report(report)


def generate_csv_report(report):
    """Generate CSV report - BEST MODEL ONLY"""
    best_model = report['best_model']
    best_metrics = report['models'][best_model]
    
    csv_lines = [
        "Metric,Value",
        f"Model,{best_model}",
        f"Accuracy,{best_metrics['accuracy']:.4f}",
        f"Precision,{best_metrics['precision']:.4f}",
        f"Recall,{best_metrics['recall']:.4f}",
        f"F1-Score,{best_metrics['f1_score']:.4f}",
        f"Generated,{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    
    return "\n".join(csv_lines)


def generate_best_model_csv(report, best_model):
    """Generate CSV report for BEST MODEL ONLY"""
    return generate_csv_report(report)


def show_model_info():
    """Model information page"""
    st.title("📊 Model Information")
    
    # Check if comparison report exists
    report_path = 'reports/comparison_report.json'
    
    if os.path.exists(report_path):
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        st.subheader("Model Comparison Results")
        
        # Find best model
        best_model = report['best_model']
        st.success(f"🏆 Best Model: **{best_model}**")
        
        # Display all models metrics
        col1, col2, col3 = st.columns(3)
        
        for idx, (model_name, metrics) in enumerate(report['models'].items()):
            if idx % 3 == 0:
                col = col1
            elif idx % 3 == 1:
                col = col2
            else:
                col = col3
            
            with col:
                st.markdown(f"### {model_name}")
                st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
                st.metric("F1-Score", f"{metrics['f1_score']:.4f}")
                st.metric("Precision", f"{metrics['precision']:.4f}")
                st.metric("Recall", f"{metrics['recall']:.4f}")
        
        # Visualization
        st.subheader("Performance Metrics")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Metrics comparison
        metrics_names = ['accuracy', 'precision', 'recall', 'f1_score']
        models = list(report['models'].keys())
        
        for metric in metrics_names:
            values = [report['models'][model][metric] for model in models]
            axes[0].plot(models, values, marker='o', label=metric.replace('_', ' ').title())
        
        axes[0].set_ylabel('Score')
        axes[0].set_title('Metrics Comparison')
        axes[0].legend()
        axes[0].set_ylim([0, 1])
        axes[0].grid(True, alpha=0.3)
        
        # F1-Score bar chart
        f1_scores = [report['models'][model]['f1_score'] for model in models]
        colors = ['green' if model == best_model else 'skyblue' for model in models]
        axes[1].bar(models, f1_scores, color=colors)
        axes[1].set_ylabel('F1-Score')
        axes[1].set_title('F1-Score by Model (Green = Best)')
        axes[1].set_ylim([0, 1])
        
        for i, v in enumerate(f1_scores):
            axes[1].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
    else:
        st.info("ℹ️ No comparison report found. Run evaluate_models.py first.")


def show_about():
    """About page"""
    st.title("ℹ️ About")
    
    st.markdown("""
    ### 🌿 Jute Leaf Disease Detection System
    
    **Version:** 1.0  
    **Last Updated:** 2024
    
    #### Overview
    This system uses deep learning to automatically detect diseases in jute leaves.
    Three state-of-the-art CNN models are compared and the best one is selected
    for production use.
    
    #### Technologies Used
    - **TensorFlow/Keras** - Deep learning framework
    - **MobileNetV2, ResNet50, VGG16** - Pre-trained CNN models
    - **Transfer Learning** - Fine-tuned on jute leaf data
    - **Streamlit** - Web interface
    
    #### Models
    - **MobileNetV2** - Lightweight, fast, 3.5M parameters
    - **ResNet50** - Balanced performance, 23.6M parameters
    - **VGG16** - Complex, accurate, 14.7M parameters
    
    #### Accuracy
    - Best model: ~94-95% accuracy
    - 3 disease classes detected
    - Real-time predictions
    
    #### Dataset
    - **Training samples:** 1,455 images
    - **Validation samples:** 365 images
    - **Classes:** 3 (Cercospora Leaf Spot, Golden Mosaic, Healthy)
    """)


# Main sidebar
with st.sidebar:
    st.title("Navigation")
    page = st.radio(
        "Go to:",
        ["Home", "Make Prediction", "Evaluation Results", "Model Info", "About"]
    )

# Page routing
if page == "Home":
    show_home()
elif page == "Make Prediction":
    show_predict()
elif page == "Evaluation Results":
    show_evaluation()
elif page == "Model Info":
    show_model_info()
elif page == "About":
    show_about()
