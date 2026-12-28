"""Éléments communs à toutes les pages du dashboard (chargement, mise en forme, cache)."""
from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src import theme as T  # noqa: E402
from src.data import charger_base, decouper  # noqa: E402

MODELES = RACINE / "models"
ASSETS = RACINE / "assets"
MARQUE = "Data<span>Actu</span>"
ACCROCHE = ("Mesurer le risque", "éclairer la décision", "créer de la valeur")


def html(code: str):
    st.markdown(code, unsafe_allow_html=True)


def configurer():
    """Style et identité de la barre latérale (la configuration de page est faite dans streamlit_app.py)."""
    st.session_state["_n_graphes"] = 0
    html(f"<style>{(ASSETS / 'style.css').read_text(encoding='utf-8')}</style>")
    with st.sidebar:
        html(f"<div class='marque'><img src='data:image/png;base64,{logo_b64()}' alt='Logo DataActu'/>"
             f"<div><div class='nom'>{MARQUE}</div><div class='projet'>Tarification non vie</div></div></div>"
             f"<div class='accroche'>{',<br>'.join(ACCROCHE)}</div>")


@st.cache_data(show_spinner=False)
def logo_b64() -> str:
    return base64.b64encode((ASSETS / "logo_dataactu.png").read_bytes()).decode()


def bandeau(titre: str, sous_titre: str, accueil: bool = False):
    """Titre de la page ; la version d'accueil est plus grande et porte la phrase d'accroche."""
    accroche = f"<div class='a'>{', '.join(ACCROCHE)}</div>" if accueil else ""
    html(f"<div class='hero{' accueil' if accueil else ''}'><img src='data:image/png;base64,{logo_b64()}' alt=''/>"
         f"<div>{accroche}<div class='t'>{titre}</div><div class='s'>{sous_titre}</div></div></div>")


def kpis(cartes: list[tuple[str, str, str]]):
    """Indicateurs sur une seule ligne (repliés à 3 puis 2 par ligne sur petit écran)."""
    corps = "".join(f"<div class='kpi'><div class='lbl'>{l}</div><div class='val'>{v}</div>"
                    f"<div class='sub'>{s}</div></div>" for l, v, s in cartes)
    html(f"<div class='kpi-grid' style='--n:{len(cartes)}'>{corps}</div>")


def encadre(texte: str, tag: str = "Lecture actuarielle"):
    html(f"<div class='insight'><span class='tag'>{tag}</span>{texte}</div>")


def question(ref: str, texte: str):
    """Rappel de la question du TD à laquelle répond l'onglet."""
    html(f"<div class='question'><span class='ref'>{ref}</span><span>{texte}</span></div>")


def choix_garantie() -> str:
    return st.segmented_control("Garantie", ["DDE", "Vol"], default="DDE", required=True, label_visibility="collapsed",
                                format_func=lambda g: "Dégât des eaux" if g == "DDE" else "Vol")


def tableau(style, titre: str = "Voir le tableau détaillé"):
    """Tableau de détail, replié pour garder la page compacte."""
    with st.expander(titre):
        st.dataframe(style, width="stretch", hide_index=True)


def pied():
    html(f"<div class='footer'><b>{MARQUE}</b> · {', '.join(ACCROCHE)}<br>"
         "Tarification non vie avec Python · GLM fréquence × coût · Master II EURIA</div>")


def _separer_titre(fig) -> tuple[str, str]:
    """Sépare le titre Plotly (« titre<br><span>sous-titre</span> ») en deux textes simples."""
    titre, _, sous = (fig.layout.title.text or "").partition("<br>")
    insecable = lambda s: s.replace("« ", "«\u00a0").replace(" »", "\u00a0»")  # noqa: E731
    return insecable(titre), insecable(re.sub(r"</?span[^>]*>", "", sous))


def graphe(fig, hauteur: int | None = None):
    """Graphique dans une carte : le titre est en HTML au-dessus du tracé, il passe donc à la ligne au lieu
    d'être rogné ou de recouvrir la légende. Les marges s'ajustent à la longueur des étiquettes."""
    n = st.session_state["_n_graphes"] = st.session_state.get("_n_graphes", 0) + 1
    titre, sous = _separer_titre(fig)
    legende = any(t.name and t.showlegend is not False for t in fig.data) and fig.layout.showlegend is not False
    legende_libre = fig.layout.legend.x is not None  # position choisie par le graphique lui-même
    en_bas = any(a.yref == "paper" and a.y == 1 and a.showarrow is False and a.xref == "paper"
                 for a in fig.layout.annotations)  # sous-titres de panneaux : la légende passe en dessous
    fig.update_layout(title=None, font_size=12, modebar=dict(bgcolor="rgba(0,20,49,0.85)", color=T.CHAMPAGNE, activecolor=T.OR_CLAIR), autosize=True, height=hauteur or max(240, (fig.layout.height or 450) - 80),
                      margin=dict(l=12, r=26, t=34 if (en_bas or (legende and not legende_libre)) else 14,
                                  b=44 if en_bas and legende else 10))
    if legende and not legende_libre:
        fig.update_layout(legend=dict(orientation="h", x=0, xanchor="left", font_size=12,
                                      **(dict(yref="container", y=0.01, yanchor="bottom") if en_bas
                                         else dict(yref="paper", y=1.02, yanchor="bottom"))))
    fig.update_xaxes(automargin=True, title_font_size=12, title_standoff=8)
    fig.update_yaxes(automargin=True, title_font_size=12, title_standoff=8)
    with st.container(key=f"carte_{n}"):
        html(f"<div class='carte-tete'><div class='ct'>{titre}</div>"
             + (f"<div class='cs'>{sous}</div>" if sous else "") + "</div>")
        st.plotly_chart(fig, width="stretch", theme=None, key=f"graphe_{n}",
                        config={"displaylogo": False, "modeBarButtons": [["toImage"]]})


@st.cache_resource(show_spinner="Chargement de la base (1,1 million de lignes)…")
def base() -> pd.DataFrame:
    return charger_base()


@st.cache_resource(show_spinner=False)
def bases_apprentissage_test():
    bda, bdt, _ = decouper(base(), seed=2016)
    return bda, bdt


@st.cache_data(show_spinner=False)
def lire(nom: str) -> pd.DataFrame:
    return pd.read_parquet(MODELES / f"{nom}.parquet")


@st.cache_data(show_spinner=False)
def lire_json(nom: str) -> dict:
    return json.loads((MODELES / f"{nom}.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def geojson() -> dict:
    return json.loads((ASSETS / "departements.geojson").read_text(encoding="utf-8"))
