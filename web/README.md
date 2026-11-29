# web/ (Rôle 4)

Interface Streamlit de Financial Report Intelligence. Thème « terminal financier + surligneur » : fond sombre, un seul accent ambre (`#F2B441`) utilisé comme un surligneur sur les chiffres et les citations, IBM Plex Sans pour le texte et IBM Plex Mono pour les nombres.

## Lancer

Depuis la **racine du dépôt** (Streamlit y lit `.streamlit/config.toml`, qui contient le thème et les polices) :

```bash
uvicorn fri.api.main:app --reload     # l'API, dans un terminal
streamlit run web/app.py              # l'interface, dans un autre
```

`API_URL` donne l'adresse de l'API (par défaut `http://localhost:8000`) :

```bash
API_URL=http://localhost:9000 streamlit run web/app.py        # PowerShell : $env:API_URL = "..."
```

Sans index, l'interface le dit et donne les commandes pour le construire (`python data/download_financebench.py --companies 15`, puis `python -m fri.ingestion.indexer`). Sans API, elle explique comment la lancer. Aucune erreur n'affiche de trace.

### Démonstration hors ligne

```bash
python scripts/demo.py            # API + interface, sans clé API ni index (faux LLM, PDF générés)
python scripts/demo.py --check    # vérifie que tout démarre et répond, puis s'arrête
```

La barre latérale affiche alors « Mode démo (LLM simulé) » (variable `FRI_DEMO=1`, posée par le script). Le guide [`docs/guide-interface.md`](../docs/guide-interface.md) explique chaque fonctionnalité, avec des captures et la route de l'agent et l'outil MCP qui répondent.

## Les deux pages

- **Accueil** : la question, les filtres (société, type de document, année, tirés de `GET /companies` et envoyés tous les trois à `POST /ask`), trois exemples (un par route de l'agent : simple, calcul, comparaison ; la comparaison écrit ses années « FY2017 », comme FinanceBench), la grille des sociétés indexées et le principe (recherche hybride, agent LangGraph, réponse citée).
- **Conversation** : l'historique (`st.session_state`), pour chaque réponse la route en pastille, le texte avec ses chiffres surlignés, les citations `[Société, Année, p. X]` en boutons et, pour une comparaison, les deux valeurs et l'écart (`st.metric`) dans l'unité de la métrique (M$, dollars par action, %, écart en points entre deux pourcentages). Un clic sur une citation affiche à droite la vraie page du PDF (`GET /page`) avec le ou les chiffres cités surlignés (une marge : les deux lignes), et les infos du document ; « Agrandir » l'ouvre en grand. Des questions de suivi sont proposées sous la dernière réponse.

« Nouvelle question » (barre latérale) efface la conversation et garde les filtres.

## Organisation

| Fichier | Rôle |
|---|---|
| `app.py` | point d'entrée : configuration, CSS, `st.navigation`, barre latérale |
| `api_client.py` | client HTTP de l'API ; toute panne devient une `ApiError` avec un message en français et les commandes à lancer |
| `formatting.py` | pur : chiffres et citations surlignés, chiffre à chercher dans le PDF, nombres à la française avec leur unité |
| `suggestions.py` | pur : filtres liés, exemples, questions de suivi |
| `state.py` | `st.session_state` : filtres, historique, question en attente, citation choisie |
| `ui.py` | éléments partagés : CSS, badges, erreurs, filtres, citations, panneau du PDF |
| `views/accueil.py`, `views/conversation.py` | les deux pages |
| `static/fonts/` | IBM Plex (licence SIL OFL, `OFL.txt`), servie par Streamlit : pas de CDN |

Le CSS de `ui.py` ne fait que ce que le thème ne sait pas faire : nombres en police mono, surligneur, pastilles, panneau du PDF qui reste visible. Le tout est protégé par des garde-fous (`ui.safe_zone`, `try/except` dans `app.py`) : une erreur dans une zone n'empêche pas d'afficher le reste de la page.

## Tests

`tests/test_web_logic.py` (fonctions pures), `tests/test_web_api_client.py` (client, pannes) et `tests/test_web_app.py` (l'application entière avec `AppTest` et une fausse API : parcours, filtres, erreurs). Ni API, ni index, ni navigateur.

La démonstration a ses propres tests : `tests/test_api_demo.py` (rapports générés, faux modèle, et chaque exemple ou suggestion de l'interface reçoit une réponse citée dont le chiffre est bien sur la page) et `tests/test_demo_script.py` (le lanceur ; son dernier test lance vraiment `scripts/demo.py --check`).

## Limites

- Le filtre « Type de document » filtre la recherche (`doc_type` dans `POST /ask`) pour les questions posées à la main ; les exemples et les suggestions cherchent dans tous les types.
- Pour une question simple ou un calcul, l'agent ne lit pas la société ni l'année dans la question : sans filtre, il cherche dans tout l'index. Les exemples et les suggestions posent donc leurs filtres.
- Le chiffre surligné dans le PDF est celui qui précède la citation dans la réponse (ou la valeur exacte d'une comparaison). Si la page l'écrit autrement (un montant en milliards que l'agent a converti en millions), la page s'affiche sans surlignage. Une page citée plusieurs fois (une marge, ou deux exercices lus dans le même rapport) surligne chacun de ses chiffres.
- Streamlit ne voit pas toujours les modifications de fichiers sur un dossier synchronisé (OneDrive) : relancer `streamlit run` après une modification du code.
