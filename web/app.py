"""Interface web de Financial Report Intelligence (Streamlit), branchée sur l'API FastAPI.

Depuis la racine du dépôt :
    uvicorn fri.api.main:app --reload    # l'API (dans un autre terminal)
    streamlit run web/app.py             # l'interface ; API_URL si l'API est ailleurs

Deux pages : Accueil (question, filtres, exemples) et Conversation (réponses citées et page du
rapport). Le thème est dans `.streamlit/config.toml`, le client HTTP dans `api_client.py`.
"""

import logging

import state
import streamlit as st
import ui
from views import accueil, conversation

logger = logging.getLogger("fri.web")

st.set_page_config(page_title="Financial Report Intelligence", layout="wide")
ui.inject_css()
state.init()

pages = {
    "accueil": st.Page(accueil.render, title="Accueil", url_path="accueil", default=True),
    "conversation": st.Page(conversation.render, title="Conversation", url_path="conversation"),
}
st.session_state[state.PAGES] = pages  # pour changer de page depuis le code (st.switch_page)
current_page = st.navigation(list(pages.values()))
ui.render_sidebar(pages)

try:
    current_page.run()
except Exception:  # dernier filet : aucune erreur ne doit afficher une trace à l'utilisateur
    logger.exception("Erreur inattendue dans l'interface")
    st.error(
        "Une erreur inattendue est survenue. Rechargez la page ; si elle revient, relancez "
        "l'interface."
    )
