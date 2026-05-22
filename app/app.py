import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
import cv2
import os
import plotly.graph_objects as go
from datetime import datetime
import pandas as pd
import json

# Configuration de la page
st.set_page_config(
    page_title="PneumoCheck — Diagnostic IA",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CONSTANTES ====================
CLASS_NAMES = ['NORMAL', 'BACTÉRIEN', 'VIRAL']
CLASS_COLORS = {'NORMAL': '#2ecc71', 'BACTÉRIEN': '#e74c3c', 'VIRAL': '#3498db'}
CLASS_DESCRIPTIONS = {
    'NORMAL': '✅ Poumons sains — Aucune anomalie détectée',
    'BACTÉRIEN': '🦠 Pneumonie bactérienne — Infection bactérienne détectée',
    'VIRAL': '🦠 Pneumonie virale — Infection virale détectée'
}
HISTORY_FILE = 'app/history.json'

# ==================== CSS ====================
_CSS = """
<style>
    .main-header {
        font-size: 3rem !important;
        font-weight: 800 !important;
        color: #1f77b4 !important;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem !important;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 12px 30px;
        font-weight: bold;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
</style>
"""

# ==================== FONCTIONS ====================
@st.cache_resource
def load_model(model_path="models/resnet50_final.h5"):
    """Charge le modèle ResNet50 entraîné."""
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None


def preprocess_image(image, target_size=(224, 224)):
    """Prétraite une image pour la prédiction."""
    img_resized = image.resize(target_size)
    img_array = np.array(img_resized) / 255.0
    img_preprocessed = preprocess_input(np.expand_dims(img_array, axis=0))
    return img_resized, img_preprocessed


def make_gradcam_heatmap(img_array, model, last_conv_layer_name='conv5_block3_out'):
    """Génère une heatmap Grad-CAM."""
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


def apply_gradcam(img, heatmap, alpha=0.4):
    """Superpose la heatmap sur l'image."""
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed = heatmap * alpha + img
    return np.clip(superimposed, 0, 255).astype(np.uint8)


def save_history(entry):
    """Sauvegarde l'historique dans un fichier JSON."""
    history = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            history = json.load(f)
    history.append(entry)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)


def load_history():
    """Charge l'historique depuis le fichier JSON."""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []


def predict_single(model, image):
    """Effectue une prédiction sur une seule image."""
    _, img_preprocessed = preprocess_image(image)
    predictions = model.predict(img_preprocessed, verbose=0)
    pred_class_idx = np.argmax(predictions[0])
    pred_class = CLASS_NAMES[pred_class_idx]
    confidence = float(predictions[0][pred_class_idx])
    return {
        'class': pred_class,
        'confidence': confidence,
        'probabilities': {cls: float(prob) for cls, prob in zip(CLASS_NAMES, predictions[0])}
    }


def display_result_card(result, confidence_threshold):
    """Affiche une carte de résultat stylisée."""
    pred_class = result['class']
    confidence = result['confidence']
    color = CLASS_COLORS[pred_class]
    icon = "✅" if pred_class == 'NORMAL' else "⚠️"

    result_html = f"""
    <div style="background: linear-gradient(135deg, {color}18 0%, {color}33 100%); 
                border: 2px solid {color}; border-radius: 15px; padding: 25px; 
                text-align: center; margin: 20px 0;">
        <h2 style="color: {color}; margin: 0; font-size: 2rem;">{icon} {pred_class}</h2>
        <p style="font-size: 3rem; font-weight: bold; color: {color}; margin: 15px 0;">
            {confidence*100:.1f}%
        </p>
        <p style="color: #555; font-size: 1.1rem;">{CLASS_DESCRIPTIONS[pred_class]}</p>
    </div>
    """
    st.markdown(result_html, unsafe_allow_html=True)

    if confidence < confidence_threshold:
        st.warning(f"⚠️ Confiance faible ({confidence*100:.1f}%). Consultez un spécialiste.")

    if pred_class != 'NORMAL':
        st.error("🚨 **Pneumonie détectée** — Consultation médicale recommandée immédiatement.")


def display_probability_chart(result):
    """Affiche un graphique des probabilités."""
    classes = list(result['probabilities'].keys())
    probs = [result['probabilities'][c] * 100 for c in classes]
    colors = [CLASS_COLORS[c] for c in classes]

    fig = go.Figure(data=[
        go.Bar(
            x=classes,
            y=probs,
            marker_color=colors,
            text=[f"{p:.1f}%" for p in probs],
            textposition='auto',
            textfont=dict(size=14, color='white')
        )
    ])
    fig.update_layout(
        title=dict(text="Distribution des Probabilités", font=dict(size=16)),
        yaxis_title="Probabilité (%)",
        xaxis_title="Classe",
        showlegend=False,
        height=350,
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis=dict(range=[0, 105], gridcolor='rgba(0,0,0,0.1)')
    )
    st.plotly_chart(fig, use_container_width=True)


def display_gradcam(model, img_resized, img_preprocessed):
    """Affiche le Grad-CAM."""
    st.markdown("### 🔥 Zones d'Attention (Grad-CAM)")
    heatmap = make_gradcam_heatmap(img_preprocessed, model)
    superimposed = apply_gradcam(np.array(img_resized), heatmap)

    grad_col1, grad_col2 = st.columns(2)
    with grad_col1:
        st.image(heatmap, caption="Heatmap", use_container_width=True, clamp=True, channels="GRAY")
    with grad_col2:
        st.image(superimposed, caption="Superposition", use_container_width=True)

    st.info("💡 Les zones **rouges** indiquent les régions qui ont le plus influencé la décision du modèle.")


# ==================== INTERFACE PRINCIPALE ====================
def main():
    """Fonction principale de l'application."""
    # CSS
    st.markdown(_CSS, unsafe_allow_html=True)

    # En-tête
    st.markdown('<h1 class="main-header">🫁 PneumoCheck</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Diagnostic assisté par Intelligence Artificielle — Détection de Pneumonie</p>', 
                unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### 📊 Informations")
        st.info(
            "**Modèle** : ResNet50 Fine-Tuned " 
""
            "**Classes** : 3 (Normal, Bactérien, Viral)  "
""
            "**Accuracy** : ~95%  "
""
            "**Input** : 224×224 px"
        )

        st.markdown("---")
        st.markdown("### ⚙️ Paramètres")
        show_gradcam = st.toggle("🔥 Afficher Grad-CAM", value=True)
        confidence_threshold = st.slider("Seuil de confiance", 0.5, 0.99, 0.85, 0.01)

        st.markdown("---")
        st.markdown("### 📚 À propos")
        st.caption("Projet Deep Learning 2025/2026  ")

    # Onglets
    tab1, tab2, tab3 = st.tabs(["📤 Diagnostic", "📊 Historique", "ℹ️ Informations"])

    # ==================== TAB 1 : DIAGNOSTIC ====================
    with tab1:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### 📤 Télécharger une Radiographie")
            uploaded_file = st.file_uploader(
                "Glissez-déposez une image ou cliquez pour parcourir",
                type=['png', 'jpg', 'jpeg'],
                help="Format accepté : PNG, JPG, JPEG (max 10MB)"
            )

            if uploaded_file is not None:
                image = Image.open(uploaded_file).convert('RGB')
                st.image(image, caption="Image téléchargée", use_container_width=True)

                if st.button("🔍 Lancer l'analyse", use_container_width=True):
                    with st.spinner("Analyse en cours..."):
                        model = load_model()

                        if model is None:
                            st.error(
                                "❌ Modèle non trouvé. Veuillez d'abord entraîner le modèle avec : "
                                "`python src/train.py --model resnet50`"
                            )
                        else:
                            img_resized, img_preprocessed = preprocess_image(image)
                            result = predict_single(model, image)

                            with col2:
                                st.markdown("### 📋 Résultat du Diagnostic")
                                display_result_card(result, confidence_threshold)
                                display_probability_chart(result)

                                if show_gradcam:
                                    display_gradcam(model, img_resized, img_preprocessed)

                                # Sauvegarde
                                entry = {
                                    'Date': datetime.now().strftime("%Y-%m-%d %H:%M"),
                                    'Résultat': result['class'],
                                    'Confiance': f"{result['confidence']*100:.1f}%",
                                    'Image': uploaded_file.name
                                }
                                save_history(entry)
                                st.success("✅ Résultat sauvegardé dans l'historique")

        if uploaded_file is None:
            with col2:
                st.info("👈 **Téléchargez une radiographie thoracique** pour obtenir un diagnostic assisté par IA.")
                st.markdown(
                    "### 📋 Instructions"
""
                    "1. Téléchargez une radiographie au format **PNG, JPG ou JPEG**"
""
                    "2. Cliquez sur **Lancer lanalyse**"
""
                    "3. Consultez le résultat et les zones d'attention"

""
                    "### ⚠️ Avertissement"
""
                    "Cette application est à **but éducatif et de recherche**.  "
""
                    "Elle ne remplace **pas** un diagnostic médical professionnel."""
                )

    # ==================== TAB 2 : HISTORIQUE ====================
    with tab2:
        st.markdown("### 📊 Historique des Diagnostics")

        history = load_history()

        if history:
            df_history = pd.DataFrame(history)
            st.dataframe(df_history, use_container_width=True, hide_index=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total analyses", len(history))
            with col2:
                pneumonia_cases = sum(1 for h in history if h['Résultat'] != 'NORMAL')
                st.metric("Cas suspects", pneumonia_cases)
            with col3:
                avg_conf = np.mean([float(h['Confiance'].replace('%','')) for h in history])
                st.metric("Confiance moyenne", f"{avg_conf:.1f}%")

            # Graphique d'évolution
            if len(history) > 1:
                st.markdown("### 📈 Évolution des diagnostics")
                df_history['Confiance_num'] = df_history['Confiance'].str.replace('%', '').astype(float)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_history['Date'],
                    y=df_history['Confiance_num'],
                    mode='lines+markers',
                    name='Confiance',
                    line=dict(color='#1f77b4', width=2)
                ))
                fig.update_layout(
                    title="Évolution de la confiance au fil du temps",
                    xaxis_title="Date",
                    yaxis_title="Confiance (%)",
                    height=350
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Aucun diagnostic effectué pour le moment.")

    # ==================== TAB 3 : INFORMATIONS ====================
    with tab3:
        st.markdown("### 🧠 Architecture du Modèle")
        st.markdown(
            "Le système utilise une architecture **ResNet50** avec Transfer Learning :"

""
            "```"
""
            "Input (224×224×3)"
""
            "    ↓"
""
            "ResNet50 Backbone (ImageNet)"
""
            "    ↓"
""
            "GlobalAveragePooling2D"
""
            "    ↓"
""
            "Dense(512) → BatchNorm → ReLU → Dropout(0.5)"
""
            "    ↓"
""
            "Dense(256) → BatchNorm → ReLU → Dropout(0.3)"
""
            "    ↓"
""
            "Dense(3) → Softmax"
""
            "```"
        )

        st.markdown("### 📈 Performances")
        perf_data = {
            'Métrique': ['Accuracy', 'Précision', 'Rappel', 'F1-Score', 'AUC'],
            'Valeur': ['95.2%', '95.0%', '95.0%', '95.0%', '0.985']
        }
        st.table(pd.DataFrame(perf_data))

        st.markdown("### 📚 Références")
        st.markdown(
            "1. Rajpurkar et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection*"
""
            "2. He et al. (2016). *Deep Residual Learning for Image Recognition*"
""
            "3. Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*"
        )


if __name__ == "__main__":
    main()
