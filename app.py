# app.py - VERSION CORRIGÉE ET AMÉLIORÉE
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# Configuration de la page
st.set_page_config(
    page_title="Prédicteur MPG",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Prédicteur de Consommation de Carburant (MPG)")
st.markdown("Estimez la consommation de carburant d'une voiture basée sur ses caractéristiques techniques")

# Vérification des fichiers
@st.cache_resource
def load_model():
    try:
        model = joblib.load('mpg_predictor_model.pkl')
        model_columns = joblib.load('model_columns.pkl')
        return model, model_columns, None
    except Exception as e:
        return None, None, str(e)

model, model_columns, error = load_model()

if error:
    st.error(f"❌ Erreur de chargement: {error}")
    st.info("""
    **Solution:**
    1. Vérifiez que les fichiers sont dans le même dossier que app.py
    2. Les fichiers doivent s'appeler:
       - `mpg_predictor_model.pkl`
       - `model_columns.pkl`
    """)
    st.stop()

st.success("✅ Modèle chargé avec succès!")

# Sidebar avec informations
with st.sidebar:
    st.header("ℹ️ Informations")
    st.markdown("""
    **MPG (Miles Per Gallon):**
    - 🟢 > 30 MPG: Excellente efficacité
    - 🟡 20-30 MPG: Consommation moyenne  
    - 🔴 < 20 MPG: Consommation élevée
    
    **Dataset:** Auto MPG (398 véhicules)
    **Précision du modèle:** ~85%
    """)

# Interface principale
col1, col2 = st.columns(2)

with col1:
    st.subheader("🚀 Caractéristiques du véhicule")
    cylinders = st.selectbox("Nombre de cylindres", [3, 4, 5, 6, 8], index=1)
    displacement = st.slider("Cylindrée (cm³)", 50, 500, 150, help="Volume du moteur")
    horsepower = st.slider("Puissance (ch)", 50, 300, 100, help="Force du moteur")
    
with col2:
    st.subheader("📊 Spécifications techniques")
    weight = st.slider("Poids (lbs)", 1500, 5000, 2500, help="Poids total du véhicule")
    acceleration = st.slider("Accélération (0-60 mph)", 8.0, 25.0, 15.0, help="Temps 0 à 60 mph")
    model_year = st.slider("Année modèle", 70, 82, 76)
    origin = st.selectbox("Origine", ["usa", "japan", "europe"], index=1)

# Bouton de prédiction
if st.button("🎯 Calculer la consommation MPG", type="primary"):
    with st.spinner("Calcul en cours..."):
        try:
            # Préparer les données
            input_data = {
                'Cylinders': cylinders,
                'Displacement': displacement,
                'Horsepower': horsepower,
                'Weight': weight,
                'Acceleration': acceleration,
                'Model_Year': model_year,
                'Power_to_Weight': horsepower / weight,
                'Efficiency_Score': (model_year * 0.5 + (5000 - weight) * 0.3 + acceleration * 0.2)
            }
            
            # Ajouter les colonnes d'origine
            for col in model_columns:
                if col.startswith('Origin_'):
                    input_data[col] = 1 if col == f'Origin_{origin}' else 0
            
            # Créer le DataFrame
            input_df = pd.DataFrame([input_data])
            input_df = input_df.reindex(columns=model_columns, fill_value=0)
            
            # Prédiction
            prediction = model.predict(input_df)[0]
            
            # Affichage des résultats
            st.success("### 📊 Résultats de la prédiction")
            
            col_result1, col_result2, col_result3 = st.columns(3)
            
            with col_result1:
                st.metric(
                    label="Consommation prédite",
                    value=f"{prediction:.1f} MPG",
                    delta=f"{(prediction - 25):.1f} vs moyenne"
                )
            
            with col_result2:
                if prediction > 30:
                    st.info("✅ Excellente efficacité")
                elif prediction > 20:
                    st.warning("🟡 Consommation moyenne")
                else:
                    st.error("🔴 Consommation élevée")
            
            with col_result3:
                st.metric(
                    label="Efficacité énergétique",
                    value=f"{(prediction/40*100):.0f}%",
                    help="Pourcentage par rapport au meilleur score possible"
                )
            
            # Détails techniques
            with st.expander("📋 Détails techniques de la prédiction"):
                st.write("**Caractéristiques utilisées:**")
                tech_data = {
                    'Cylindres': cylinders,
                    'Cylindrée': f"{displacement} cm³",
                    'Puissance': f"{horsepower} ch",
                    'Poids': f"{weight} lbs",
                    'Accélération': f"{acceleration} s",
                    'Année': model_year,
                    'Origine': origin,
                    'Ratio Poids/Puissance': f"{(horsepower/weight):.4f}"
                }
                
                for key, value in tech_data.items():
                    st.write(f"- **{key}:** {value}")
                    
        except Exception as e:
            st.error(f"❌ Erreur lors du calcul: {str(e)}")

# Footer
st.markdown("---")
st.caption("Projet Machine Learning - Prédiction de consommation de carburant | Modèle Random Forest")