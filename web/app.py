"""Interface web de Financial Report Intelligence (Streamlit), branchée sur l'API FastAPI.

Depuis la racine du dépôt :
    uvicorn fri.api.main:app --reload    # l'API (dans un autre terminal)
    streamlit run web/app.py             # l'interface ; API_URL si l'API est ailleurs

Quatre pages : Accueil (question, filtres, exemples), Conversation (réponses citées et page du
rapport), Comparer (une métrique sur deux exercices) et Explorer (les passages trouvés par la
recherche, sans LLM).
Le thème est dans `.streamlit/config.toml`, le client HTTP dans `api_client.py`.
"""

import logging

import state
import streamlit as st
import ui
from views import accueil, comparer, conversation, explorer

logger = logging.getLogger("fri.web")

st.set_page_config(page_title="Financial Report Intelligence", layout="wide")
ui.inject_css()
state.init()

pages = {
    "accueil": st.Page(accueil.render, title="Accueil", url_path="accueil", default=True),
    "conversation": st.Page(conversation.render, title="Conversation", url_path="conversation"),
    "comparer": st.Page(comparer.render, title="Comparer", url_path="comparer"),
    "explorer": st.Page(explorer.render, title="Explorer", url_path="explorer"),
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
