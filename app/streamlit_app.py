"""Point d'entrée du dashboard (fichier principal pour Streamlit Community Cloud)."""
from pathlib import Path

import streamlit as st

ICI = Path(__file__).resolve().parent
st.set_page_config(page_title="Tarification non vie · DataActu", page_icon=str(ICI.parent / "assets" / "logo_dataactu.png"),
                   layout="wide", initial_sidebar_state="auto")


def page(fichier: str, url: str, titre: str, icone: str, **kw):
    return st.Page(ICI / "vues" / fichier, url_path=url, title=titre, icon=f":material/{icone}:", **kw)


pages = {
    "Vue d'ensemble": [
        page("0_Accueil.py", "accueil", "Accueil", "home", default=True),
        page("1_Portefeuille.py", "portefeuille", "Portefeuille", "bar_chart"),
        page("2_Analyses_univariees.py", "analyses", "Analyses de sinistralité", "search"),
    ],
    "Modélisation": [
        page("3_GLM_Frequence.py", "glm_frequence", "GLM fréquence", "show_chart"),
        page("4_Cout_et_Prime_pure.py", "cout_prime_pure", "Coût et prime pure", "euro"),
        page("5_Simulateur_de_prime.py", "simulateur", "Simulateur de prime", "calculate"),
    ],
    "Marché et risques": [
        page("6_Marche_concurrentiel.py", "marche", "Marché concurrentiel", "groups"),
        page("7_Sinistres_graves.py", "sinistres_graves", "Sinistres graves", "warning"),
    ],
}
st.navigation(pages).run()
