# diagclinikapp.py - Logiciel d'Analyse pour l'Essai Clinique sur l'Autogestion des Soins pour l'Anxiété
# Version Adaptée pour Streamlit - Septembre 2025
# Déployable sur Streamlit Sharing via GitHub.
# Instructions de Déploiement :
# 1. Créez un repo GitHub avec ce fichier comme 'app.py'.
# 2. Ajoutez 'requirements.txt' : pandas numpy matplotlib seaborn scipy statsmodels scikit-learn streamlit
# 3. Allez sur share.streamlit.io, connectez votre GitHub, déployez l'app.
# 4. Utilisation : Ouvrez le lien, uploadez CSV ou générez exemple.

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
import io
warnings.filterwarnings('ignore')

# Classes des modules (condensées du code original)
class ImportationNettoyageDonnees:
    def __init__(self, data):
        self.donnees_brutes = data
        self.donnees_nettoyees = None

    def nettoyer_donnees(self):
        self.donnees_nettoyees = self.donnees_brutes.copy()
        for col in self.donnees_nettoyees.select_dtypes(include=[np.number]).columns:
            self.donnees_nettoyees[col].fillna(self.donnees_nettoyees[col].median(), inplace=True)
        for col in self.donnees_nettoyees.select_dtypes(include=['object']).columns:
            if not self.donnees_nettoyees[col].mode().empty:
                self.donnees_nettoyees[col].fillna(self.donnees_nettoyees[col].mode()[0], inplace=True)
        return self.donnees_nettoyees

    def preparer_donnees_analyse(self):
        if 'score_anxiete_debut' in self.donnees_nettoyees and 'score_anxiete_fin' in self.donnees_nettoyees:
            self.donnees_nettoyees['changement_anxiete'] = self.donnees_nettoyees['score_anxiete_fin'] - self.donnees_nettoyees['score_anxiete_debut']
            median_initial = self.donnees_nettoyees['score_anxiete_debut'].median()
            self.donnees_nettoyees['retablissement'] = (self.donnees_nettoyees['changement_anxiete'] <= -0.5 * median_initial).astype(int)
        return self.donnees_nettoyees

class AnalyseDescriptive:
    def __init__(self, donnees):
        self.donnees = donnees

    def statistiques_descriptives(self):
        return self.donnees.describe()

    def comparer_groupes(self, var_groupe, vars_resultat):
        results = {}
        if var_groupe in self.donnees:
            for var in vars_resultat:
                if var in self.donnees:
                    g1 = self.donnees[self.donnees[var_groupe] == 0][var].dropna()
                    g2 = self.donnees[self.donnees[var_groupe] == 1][var].dropna()
                    if len(g1) > 1 and len(g2) > 1:
                        t, p = stats.ttest_ind(g1, g2)
                        results[var] = f"t={t:.3f}, p={p:.3f}"
        return results

# Ajoutez d'autres classes si nécessaire (AnalyseInferentielle, etc.), condensées pour l'app.

# Fonction pour générer données exemple
@st.cache_data
def generer_donnees_exemple():
    np.random.seed(42)
    n = 414
    donnees = pd.DataFrame({
        'id_participant': range(1, n+1),
        'groupe': np.random.binomial(1, 0.5, n),  # 0=TAU, 1=SMS
        'age': np.random.normal(42, 12, n).clip(18, 80),
        'sexe': np.random.choice(['F', 'M'], n, p=[0.6, 0.4]),
        'score_anxiete_debut': np.random.normal(16, 4, n).clip(0, 21),
        'score_anxiete_fin': np.random.normal(12.5, 5, n).clip(0, 21),
        'score_anxiete_12mois': np.random.normal(13, 5, n).clip(0, 21),
        'score_depression_fin': np.random.normal(10, 4, n).clip(0, 27),
        'score_qualite_vie_fin': np.random.normal(70, 12, n).clip(0, 100),
        'nb_visites_medecin': np.random.poisson(2, n),
        'retablissement': np.random.binomial(1, 0.6, n)
    })
    mask_sms = donnees['groupe'] == 1
    donnees.loc[mask_sms, 'score_anxiete_fin'] -= 3.5
    donnees.loc[mask_sms, 'retablissement'] = np.random.binomial(1, 0.7, sum(mask_sms))
    return donnees

# Streamlit App
st.title("Logiciel d'Analyse pour l'Essai Clinique sur l'Anxiété - Roberge 2025")

st.sidebar.header("Options")
if st.sidebar.button("Générer Données Exemple"):
    df = generer_donnees_exemple()
    st.session_state['df'] = df
    st.success("Données exemple générées !")

uploaded_file = st.sidebar.file_uploader("Importer CSV", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.session_state['df'] = df
    st.success("Données importées !")

if 'df' in st.session_state:
    df = st.session_state['df']
    importeur = ImportationNettoyageDonnees(df)
    df_clean = importeur.nettoyer_donnees()
    df_prep = importeur.preparer_donnees_analyse()
    st.subheader("Aperçu des Données")
    st.dataframe(df_prep.head())

    analyse_desc = AnalyseDescriptive(df_prep)

    if st.button("Statistiques Descriptives"):
        st.subheader("Statistiques Descriptives")
        st.dataframe(analyse_desc.statistiques_descriptives())

    if st.button("Comparer Groupes (Anxiété, Dépression)"):
        st.subheader("Comparaison Groupes")
        results = analyse_desc.comparer_groupes('groupe', ['score_anxiete_fin', 'score_depression_fin'])
        for var, res in results.items():
            st.write(f"{var}: {res}")

    if st.button("Visualiser Scores Anxiété par Groupe"):
        fig, ax = plt.subplots()
        sns.boxplot(x='groupe', y='score_anxiete_fin', data=df_prep, ax=ax)
        ax.set_title("Scores Anxiété par Groupe (0=TAU, 1=SMS)")
        st.pyplot(fig)

    if st.button("Générer Rapport MD"):
        rapport = f"# Rapport Analyse - {pd.Timestamp.now().strftime('%Y-%m-%d')}\n\n"
        rapport += f"Échantillon: {len(df_prep)} participants.\n"
        rapport += df_prep.describe().to_markdown()
        buffer = io.BytesIO(rapport.encode())
        st.download_button("Télécharger Rapport MD", buffer, file_name="rapport_anxiete.md")

# Ajoutez plus d'analyses (inférentielles, prédictives) en suivant le pattern.
# Pour déploiement complet, étendez avec les classes manquantes du code original.