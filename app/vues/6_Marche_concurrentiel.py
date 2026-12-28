"""Ex VI : marché concurrentiel entre 3 assureurs, antisélection et marge optimale."""
import commun as C
import numpy as np
import pandas as pd
import streamlit as st

from src import graphiques as GR
from src import theme as T
from src.marche import balayage_cellules, repartition_cellules, simuler_cellules

C.configurer()
C.bandeau("Marché concurrentiel", "Exercice VI · 3 assureurs en concurrence sur la garantie Dégât des eaux")

cell = C.lire("ex6_cellules_test")
NOMS = ["Assureur 1", "Assureur 2", "Assureur 3"]
VARIABLES = ["Nbpieces", "Nbpers", "Qualite", "Local"]
ASSUREURS = {  # nom : (description, variables du tarif, marge de l'énoncé en %)
    "Assureur 1": ("Aucune variable : le même tarif pour tous", [], 30),
    "Assureur 2": ("Trois variables, sans le type de local", ["Nbpieces", "Nbpers", "Qualite"], 15),
    "Assureur 3": ("Quatre variables, le tarif le plus segmenté", VARIABLES, 15),
}

C.html("""<div class='enonce'><div class='h'>L'énoncé</div>
Trois assureurs se disputent les <b>812 095 contrats</b> de la base test. Chacun estime sa prime pure DDE avec un GLM de Poisson
(fréquence) et un GLM Gamma (coût moyen), mais <b>avec ses propres variables</b>, puis ajoute sa marge :
<b class='formule'>prime commerciale = prime pure × (1 + marge)</b>. Chaque assuré choisit l'assureur <b>le moins cher</b>.</div>""")

marges, resultats = {}, {}
for i, (col, nom) in enumerate(zip(st.columns(3), NOMS), start=1):
    description, utilisees, marge_td = ASSUREURS[nom]
    puces = "".join(f"<li class='{'oui' if v in utilisees else 'non'}'>{GR.LIB(v)}</li>" for v in VARIABLES)
    with col, st.container(key=f"assureur_{i}"):
        C.html(f"<div class='ass'><div class='n'>{nom}</div><div class='d'>{description}</div>"
               f"<div class='v'>Variables du tarif (fréquence et coût)</div><ul>{puces}</ul></div>")
        marges[nom] = st.slider(f"Marge de l'{nom.lower()} (énoncé : {marge_td} %)", 0, 60, marge_td, 1,
                                format="%d %%", key=f"marge_{i}") / 100
        resultats[nom] = st.empty()
sim = simuler_cellules(cell, marges)
s = sim["synthese"].set_index("Assureur")
for nom, zone in resultats.items():
    r = s.loc[nom]
    zone.markdown(f"<div class='res'><div><div class='l'>Résultat</div><div class='x {'gain' if r['Résultat'] >= 0 else 'perte'}'>"
                  f"{T.fmt_eur(r['Résultat'])}</div></div><div><div class='l'>Part de marché</div><div class='x'>"
                  f"{T.fmt_pct(r['Part de marché'], 1)}</div></div><div><div class='l'>S/P</div><div class='x'>"
                  f"{T.fmt_pct(r['S/P'], 0) if pd.notna(r['S/P']) else '-'}</div></div></div>", unsafe_allow_html=True)

t0, t1, t2, t3 = st.tabs(["Question 0 · Seul sur le marché", "Question 1 · Marché simulé",
                          "Questions 2 et 3 · Antisélection", "Question 4 · Marge optimale"])
with t0:
    C.question("Question 0", "Calculer le résultat de chaque assureur si celui-ci était seul sur le marché (sur la base test).")
    C.graphe(GR.resultats_assureurs(s["Résultat seul"].to_dict(), s["Résultat"].to_dict()))
    C.encadre("Seul sur le marché, chaque assureur encaisse toute la base test : son résultat vaut la marge appliquée à une "
              "prime pure bien calibrée en moyenne. L'assureur 1, avec sa marge de 30 %, serait le plus rentable. "
              "La segmentation n'a aucune valeur tant qu'il n'y a pas de concurrence.")
with t1:
    C.question("Question 1", "Simuler le marché concurrentiel présenté ci-dessus. Pour chaque assureur, calculer la répartition "
               "de la variable Local, le résultat et la part de marché.")
    c1, c2 = st.columns([2, 3])
    with c1:
        C.graphe(GR.parts_de_marche(s["Part de marché"].to_dict()), hauteur=300)
    with c2:
        C.graphe(GR.repartition_variable(repartition_cellules(cell, sim["choix"], "Local", NOMS), "Local"), hauteur=280)
    c1, c2 = st.columns(2)
    with c1:
        C.graphe(GR.repartition_variable(repartition_cellules(cell, sim["choix"], "Nbpieces", NOMS), "Nbpieces"), hauteur=280)
    with c2:
        C.graphe(GR.ratio_sp(s["S/P"].to_dict()), hauteur=280)
    C.tableau(sim["synthese"].style.format({"Marge": "{:.0%}", "Nb contrats": "{:,.0f}", "Part de marché": "{:.1%}",
                                               "Primes encaissées": "{:,.0f} €", "Sinistres payés": "{:,.0f} €",
                                               "Résultat": "{:,.0f} €", "S/P": "{:.1%}", "Résultat seul": "{:,.0f} €",
                                               "S/P seul": "{:.1%}"}, thousands=" ", decimal=","),
              "Voir le détail par assureur")
with t2:
    C.question("Question 2", "Définir l'antisélection en assurance. Expliquer pourquoi celle-ci se retrouve dans un marché "
               "concurrentiel.")
    C.encadre("L'<b>antisélection</b> est la situation où l'assureur attire les risques qu'il tarife trop bas, parce que "
              "l'assuré (ou le marché) connaît mieux le risque que lui. Dans un marché concurrentiel, chaque assuré choisit "
              "le prix le plus bas : un assureur qui segmente moins finement que ses concurrents récupère mécaniquement les "
              "<b>mauvais risques sous-tarifés</b> et perd les bons risques, partis chez le concurrent qui les a vus "
              "moins chers. Son portefeuille se dégrade, il doit monter ses prix, perd encore ses meilleurs clients : "
              "c'est la spirale de l'antisélection.", "Définition et mécanisme")
    C.question("Question 3", "Expliquer et interpréter les résultats de la question 1, en se basant notamment sur l'analyse "
               "univariée de la variable Local.")
    bd = C.base()
    uni = bd.groupby("Local", observed=True).agg(Expo=("Expo", "sum"), Nb=("Sini_DDE", "sum"), Ch=("Cout_DDE", "sum"))
    uni["Prime pure"] = uni["Ch"] / uni["Expo"]
    uni = uni.reset_index()
    uni["Fréquence"] = uni["Nb"] / uni["Expo"]
    uni["Coût moyen"] = uni["Ch"] / uni["Nb"]
    uni["Part expo"] = uni["Expo"] / uni["Expo"].sum()
    uni["Nb_sinistres"] = uni["Nb"]; uni["Exposition"] = uni["Expo"]; uni["Charge"] = uni["Ch"]
    C.graphe(GR.univarie(uni, "Local", "DDE", "Prime pure"))
    rep = repartition_cellules(cell, sim["choix"], "Local", NOMS)
    m2 = rep.loc["Assureur 2", "Maison"] if "Maison" in rep.columns else np.nan
    m3 = rep.loc["Assureur 3", "Maison"] if "Maison" in rep.columns else np.nan
    C.encadre(f"<b>Lecture de la question 1 à la lumière de l'analyse univariée de Local</b> : les maisons ont la fréquence "
              f"la plus basse mais le coût moyen le plus élevé ; leur prime pure brute paraît plus forte, mais c'est un effet de "
              f"structure (maisons grandes et occupées par des propriétaires). À taille, composition et qualité égales, le GLM "
              f"de l'assureur 3 trouve une maison environ 20 % moins risquée qu'un appartement. L'assureur 2 ignore Local : il "
              f"<b>surtarife les maisons et sous-tarife les appartements</b>. L'assureur 3 capte donc les maisons "
              f"({T.fmt_pct(m3, 0)} de son portefeuille) et l'assureur 2 garde les appartements sous-tarifés "
              f"({T.fmt_pct(m2, 0)} de maisons seulement), d'où sa perte malgré une marge identique. L'assureur 1, sans "
              f"segmentation, ne gagne que les profils dont le risque dépasse son prix moyen majoré de 30 % : il subit le plus "
              f"l'antisélection.")
with t3:
    C.question("Question 4", "Calculer la marge optimale (au % près) de l'assureur 3, celle qui maximise son résultat, les "
               "assureurs 1 et 2 ne changeant pas leurs tarifs.")
    grille = np.round(np.arange(0.0, 0.601, 0.005), 3)
    res3, parts3 = balayage_cellules(cell, {**marges}, "Assureur 3", grille)
    j = int(res3.argmax())
    grille_pct = np.arange(0, 61) / 100
    res_pct, _ = balayage_cellules(cell, {**marges}, "Assureur 3", grille_pct)
    m_pct = grille_pct[int(res_pct.argmax())]
    C.graphe(GR.courbe_marge(grille, res3, parts3, (m_pct, res_pct.max())))
    C.kpis([("Marge optimale (au % près)", f"{T.fmt_pct(m_pct, 0)}", f"résultat {T.fmt_eur(res_pct.max())}"),
            ("Marge actuelle", T.fmt_pct(marges['Assureur 3'], 0), f"résultat {T.fmt_eur(s.loc['Assureur 3', 'Résultat'])}"),
            ("Gain potentiel", T.fmt_eur(res_pct.max() - s.loc["Assureur 3", "Résultat"]), "en ajustant la seule marge")])
    C.encadre("Le résultat de l'assureur 3 est une fonction en escalier de sa marge : à chaque hausse, il gagne en prime "
              "unitaire mais perd des cellules au profit des concurrents. L'optimum réalise le meilleur compromis "
              "<b>prix × volume</b>. Au-delà, l'assureur passe au-dessus du prix de l'assureur 2 sur des segments entiers "
              "et son résultat chute. Le calcul suppose des concurrents figés : en pratique, ils réagiraient.")
C.pied()
