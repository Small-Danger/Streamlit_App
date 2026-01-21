# 🫀 Mini-projet : Prédiction du risque de maladie cardiaque

## 🎯 Objectif
Ce projet de machine learning vise à prédire le risque de maladie cardiaque (CHD) à partir de données médicales et comportementales.  
Il couvre toute la chaîne : prétraitement, réduction de dimension, équilibrage des classes, modélisation, tuning, sauvegarde et déploiement via Streamlit.

---

## 📁 Structure du projet

MiniProjetCHD/ │ 
├── Model.pkl           # Modèle KNN final sauvegardé 
├── app.py              # Application Streamlit 
├── requirements.txt    # Dépendances Python 
├── README.md          # Ce fichier


---

## ⚙️ Installation des dépendances

Ouvrir un terminal ou Anaconda Prompt :

```bash
pip install -r requirements.txt
Ou manuellement :
pip install streamlit scikit-learn imbalanced-learn joblib pandas numpy
Lancer l'application en local
Dans le terminal :

bash
cd chemin/vers/MiniProjetCHD
streamlit run app.py
L'application s'ouvrira automatiquement dans votre navigateur à l'adresse :
http://localhost:8501

Déploiement sur Streamlit Cloud
Créez un dépôt GitHub contenant :

Model.pkl

app.py

requirements.txt

README.md

Connectez-vous à Streamlit Cloud

Cliquez sur "New app" et sélectionnez votre dépôt

Lancez l’application en ligne