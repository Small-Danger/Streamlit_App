import streamlit as st
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Charger le modèle
model = joblib.load('Model.pkl')


def _ensure_simple_imputer_fill_dtype(estimator):
    """Compatibilité: certains modèles sauvegardés n'ont pas _fill_dtype."""
    if isinstance(estimator, SimpleImputer):
        if not hasattr(estimator, "_fill_dtype"):
            if hasattr(estimator, "statistics_"):
                estimator._fill_dtype = estimator.statistics_.dtype
            else:
                estimator._fill_dtype = object
        return
    if isinstance(estimator, Pipeline):
        for _, step in estimator.steps:
            _ensure_simple_imputer_fill_dtype(step)
        return
    if isinstance(estimator, ColumnTransformer):
        for _, transformer, _ in estimator.transformers_:
            if transformer in ("drop", "passthrough"):
                continue
            _ensure_simple_imputer_fill_dtype(transformer)
        return
    if hasattr(estimator, "transformer_list"):
        for _, transformer in estimator.transformer_list:
            _ensure_simple_imputer_fill_dtype(transformer)
        return
    if hasattr(estimator, "estimators_"):
        for _, sub_estimator in estimator.estimators_:
            _ensure_simple_imputer_fill_dtype(sub_estimator)
        return
    if hasattr(estimator, "estimators"):
        for sub_estimator in estimator.estimators:
            _ensure_simple_imputer_fill_dtype(sub_estimator)


_ensure_simple_imputer_fill_dtype(model)

st.title("Prédiction du risque de maladie cardiaque")

# Champs de saisie
sbp = st.number_input("sbp (pression artérielle)", value=132.0)
tobacco = st.number_input("tobacco (consommation tabac)", value=3.0)
ldl = st.number_input("ldl (cholestérol LDL)", value=4.5)
adiposity = st.number_input("adiposity (indice adiposité)", value=25.0)
typea = st.number_input("typea (score personnalité type A)", value=50.0)
obesity = st.number_input("obesity (indice obésité)", value=26.0)
alcohol = st.number_input("alcohol (consommation alcool)", value=5.0)
age = st.number_input("age", value=45.0)
famhist = st.selectbox("famhist (antécédents familiaux)", options=["Present", "Absent"])

# Construire l'exemple
input_dict = {
    'sbp': [sbp], 'tobacco': [tobacco], 'ldl': [ldl], 'adiposity': [adiposity],
    'typea': [typea], 'obesity': [obesity], 'alcohol': [alcohol], 'age': [age],
    'famhist': [famhist]
}
X_new = pd.DataFrame(input_dict)

# Prédiction
if st.button("Prédire"):
    pred = model.predict(X_new)[0]
    proba = model.predict_proba(X_new)[0][1]
    st.write(f"**Prédiction (chd)** : {pred}")
    st.write(f"**Probabilité (chd=1)** : {proba:.2f}")
