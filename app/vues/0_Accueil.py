"""Page d'accueil du dashboard de tarification non vie."""
import commun as C
import streamlit as st

from src import graphiques as GR
from src import theme as T
from src.indicateurs import indicateurs_globaux, table_par_exercice

C.configurer()
C.bandeau("Tarification non vie · Assurance habitation",
          "Modèles GLM fréquence × coût moyen sur 1,1 million de contrats · garanties Dégât des eaux (DDE) et Vol · 2006-2013",
          accueil=True)

bd = C.base()
g_dde, g_vol = indicateurs_globaux(bd, "DDE"), indicateurs_globaux(bd, "Vol")
C.kpis([
    ("Contrats", T.fmt_nb(g_dde["Nb contrats"]), "lignes de la base"),
    ("Exposition", T.fmt_nb(g_dde["Exposition"]), "années-polices"),
    ("Sinistres DDE", T.fmt_nb(g_dde["Nb sinistres"]), f"fréquence {T.fmt_pct(g_dde['Fréquence'])}"),
    ("Coût moyen DDE", T.fmt_eur(g_dde["Coût moyen"]), f"charge {T.fmt_eur(g_dde['Charge'] / 1e6, 1)[:-2]} M€"),
    ("Prime pure DDE", T.fmt_eur(g_dde["Prime pure"], 2), "par an et par contrat"),
    ("Prime pure Vol", T.fmt_eur(g_vol["Prime pure"], 2), f"fréquence {T.fmt_pct(g_vol['Fréquence'])}"),
])

SOMMAIRE = [
    ("1_Portefeuille.py", "Portefeuille", "indicateurs par exercice, sinistres extrêmes"),
    ("2_Analyses_univariees.py", "Analyses de sinistralité", "variables, âge, carte, lois"),
    ("3_GLM_Frequence.py", "GLM fréquence", "comparaison, relativités, sélection"),
    ("4_Cout_et_Prime_pure.py", "Coût et prime pure", "GLM Gamma, lift, Lorenz"),
    ("5_Simulateur_de_prime.py", "Simulateur de prime", "tarif d'un logement en temps réel"),
    ("6_Marche_concurrentiel.py", "Marché concurrentiel", "3 assureurs, marge optimale"),
    ("7_Sinistres_graves.py", "Sinistres graves", "écrêtement et mutualisation"),
]
c1, c2 = st.columns([3, 2])
with c1:
    C.graphe(GR.kpi_exercice(table_par_exercice(bd, "DDE"), "DDE"), hauteur=315)
with c2:
    with st.container(key="sommaire"):
        st.markdown("### Explorer le projet")
        for fichier, nom, contenu in SOMMAIRE:
            st.page_link(f"vues/{fichier}", label=f"**{nom}** : {contenu}", width="stretch")

c1, c2 = st.columns([3, 2])
with c1:
    C.encadre("On modélise séparément <b>le nombre de sinistres</b> (GLM de Poisson, l'exposition en <i>offset</i>) "
              "et <b>le coût moyen d'un sinistre</b> (GLM Gamma, lien log, pondéré par le nombre de sinistres). "
              "Le produit des deux donne la <b>prime pure</b>, la prime commerciale ajoute la marge.",
              "Prime pure = Fréquence × Coût moyen")
with c2:
    C.encadre("Le découpage suit l'énoncé du TD (<b>seed 2016</b>) : les modèles sont estimés sur 300 000 lignes "
              "d'apprentissage et validés sur les 812 095 lignes de test.", "Méthodologie")
C.pied()
