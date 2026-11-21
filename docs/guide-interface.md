# Guide de l'interface

Ce guide explique l'application **fonctionnalité par fonctionnalité** : ce qu'elle fait, une question d'exemple, ce qu'on voit à l'écran, et **quelle partie du système répond** (route de l'API, route de l'agent, outil MCP). Il sert à comprendre l'application et à la présenter au jury.

Les captures viennent de la **démonstration hors ligne** (`python scripts/demo.py`) : l'interface et l'API sont les vraies, seuls le modèle de langage (simulé) et les rapports (PDF générés) sont fictifs. Voir [« Ce qui est réel, ce qui est simulé »](#ce-qui-est-réel-ce-qui-est-simulé).

## Lancer la démonstration

Depuis la racine du dépôt, avec le Python du `.venv` (PowerShell) :

```powershell
cd C:\Users\wahbi\OneDrive\Bureau\dev\fri-project
.\.venv\Scripts\python.exe scripts\demo.py            # API + interface, ouvre le navigateur
.\.venv\Scripts\python.exe scripts\demo.py --check    # vérifie que tout démarre, puis s'arrête
```

- Ni clé API, ni index, ni réseau. Le terminal affiche les adresses (`http://127.0.0.1:8501` et `:8000` par défaut ; si ces ports sont pris, le script prend les suivants et le dit).
- `Ctrl+C` arrête tout. Pour montrer l'interface quand l'API tombe : taper `a` puis Entrée dans ce terminal (arrête l'API), puis `a` et Entrée de nouveau (la relance).
- Autres options : `--no-browser`, `--api-port`, `--web-port`, `--delay 0` (supprime la pause du faux modèle).

Avec les vrais rapports et un vrai modèle (clé dans `.env`) :

```powershell
python -m fri.ingestion.indexer             # construit l'index (une fois)
uvicorn fri.api.main:app --reload           # terminal 1 : l'API
streamlit run web/app.py                    # terminal 2 : l'interface
```

## Qui répond à quoi

```
Navigateur ──> Interface Streamlit (web/) ──HTTP──> API FastAPI (src/fri/api/)
                                                         │
   POST /ask ────────────────────────────────────────────┼──> Agent LangGraph (src/fri/agent/)
                                                         │      router ─┬─ simple ──────> search_filings
                                                         │              ├─ calcul ──────> search_filings
                                                         │              └─ comparaison ─> compare_years
                                                         │                                 └─> get_financial_metric (x2)
                                                         │                                       └─> search_filings
   GET /companies · GET /health ─────────────────────────┼──> manifest.json de l'index
   GET /page ────────────────────────────────────────────┴──> PDF du rapport (PyMuPDF) + surlignage
```

Les trois **outils MCP** (`search_filings`, `get_financial_metric`, `compare_years`) sont des fonctions de `src/fri/mcp_server/tools.py`. L'agent les appelle directement ; le serveur MCP (Claude Desktop, MCP Inspector) expose les **mêmes** fonctions : un seul chemin de recherche à tester.

| Fonctionnalité | Route de l'API | Route de l'agent | Outil MCP |
|---|---|---|---|
| [Accueil, sociétés, filtres](#1-laccueil-et-les-filtres) | `GET /companies` | aucune | aucun |
| [État de l'API et de l'index](#11-la-barre-latérale) | `GET /health` | aucune | aucun |
| [Question simple](#3-une-question-simple) | `POST /ask` | `simple` | `search_filings` |
| [Calcul](#4-un-calcul-une-marge) | `POST /ask` | `calcul` | `search_filings` |
| [Comparaison de deux années](#5-une-comparaison-entre-deux-années) | `POST /ask` | `comparaison` | `compare_years` (puis `get_financial_metric` ×2, `search_filings`) |
| [Citations et page du PDF](#6-les-citations-et-la-page-du-rapport) | `GET /page` | aucune | aucun |
| [Agrandir](#7-agrandir-la-page) | `GET /page` (image déjà chargée) | aucune | aucun |
| [Questions de suivi](#8-les-questions-de-suivi) | `POST /ask` au clic | selon la question | selon la question |
| [Nouvelle question](#9-nouvelle-question) | aucune (interface seule) | aucune | aucun |
| [Question sans réponse dans les rapports](#10-une-question-hors-sujet) | `POST /ask` | `simple` (sans appel au modèle) | `search_filings` |
| [API arrêtée](#12-quand-lapi-sarrête) | aucune | aucune | aucun |

### Comment l'agent choisit sa route

Le routeur n'appelle pas le modèle : il suit des **règles** (`classify_question`, `src/fri/agent/graph.py`).

- **deux années** citées dans la question → `comparaison` ;
- sinon un **mot de calcul** (marge, ratio, taux, %, moyenne, évolution…) → `calcul` ;
- sinon → `simple`.

Dans tous les cas, la réponse cite ses sources sous la forme `[Société, Année, p. X]`, et une citation qui ne correspond à aucun passage fourni au modèle est retirée.

---

## 1. L'accueil et les filtres

![L'accueil](img/01-accueil.png)

**À quoi ça sert.** Poser une question, restreindre la recherche, essayer un exemple, voir quelles sociétés sont indexées.

**Ce qu'on voit.**

- le titre, avec le mot-clé surligné comme au marqueur ;
- le champ de question et le bouton **Demander** ;
- trois **filtres** : société, type de document, année ;
- trois **exemples** de questions, un par route de l'agent (simple, calcul, comparaison) ;
- la grille des **sociétés indexées** (nombre de documents, années) avec un bouton **Filtrer** ;
- « Comment ça marche » : recherche hybride, agent LangGraph, réponse citée.

**Qui répond.** `GET /companies` : l'API lit `manifest.json` (la liste des rapports de l'index), range les sociétés par ordre alphabétique et garde le résultat en mémoire tant que le fichier ne change pas. Les exemples sont **calculés à partir de ces documents** : ils portent toujours sur des rapports qui existent.

**Code.** `web/views/accueil.py`, `web/suggestions.py` (exemples), `src/fri/api/catalog.py` (catalogue).

### 2. Les filtres liés

![Les filtres](img/02-filtres-lies.png)

**Exemple.** Choisir la société **3M** : la liste des années se réduit à **2017** et **2018**, les seules qui existent pour 3M.

- Société → type de document → année : un choix ne propose que ce qui existe.
- Les filtres **restent** quand on change de page ou de question (dans `st.session_state`).
- Ils sont transmis à l'agent (`company`, `year` dans `POST /ask`), qui ne cherche que dans ces rapports.
- Le filtre « type de document » ne fait que **réduire les années proposées** : l'API et l'agent filtrent par société et par année, pas par type.

## 3. Une question simple

![Question simple : l'agent travaille](img/03-en-cours.png)

**Exemple.** « Quelles sont les dépenses d'investissement (capital expenditure) de 3M en 2018 ? »

Pendant que l'agent cherche, un indicateur de progression s'affiche, la question reste visible, et le panneau de droite dit où la page apparaîtra.

![Question simple : la réponse](img/04-question-simple.png)

**Ce qu'on voit.**

- le **badge de route** (« Question simple ») ;
- la réponse, avec les **chiffres** et les **citations** surlignés en ambre ;
- un bouton par citation, ici `[3M, 2018, p. 58]` ;
- à droite, **la vraie page 58 du rapport**, avec la ligne « Purchases of property, plant and equipment » surlignée ;
- sous la réponse, des [questions de suivi](#8-les-questions-de-suivi).

**Qui répond.** `POST /ask` → agent, route **`simple`** : le nœud `retrieve` appelle l'outil MCP **`search_filings`** (recherche hybride filtrée par société et année), puis le nœud `answer` donne les passages au modèle et lui demande une réponse citée.

> Dans la démonstration, la recherche est un retriever en mémoire et le modèle est simulé ; avec le vrai index, `search_filings` fait de la recherche BM25 + vectorielle fusionnée (RRF).

## 4. Un calcul (une marge)

![Calcul : la marge opérationnelle](img/05-calcul-marge.png)

**Exemple.** « Quelle est la marge opérationnelle (operating margin) de 3M en 2018 ? »

**Ce qu'on voit.** Le badge **Calcul**, puis la réponse en trois temps : les **valeurs utilisées** (chacune avec sa source), le **calcul** (7 207 / 32 765) et le **résultat** (22,0 %). Comme les deux valeurs sont sur la même page, il n'y a qu'**une** citation, et **les deux lignes** (résultat d'exploitation et chiffre d'affaires) sont surlignées dans le PDF ; le panneau indique « Surligné : 7,207 · 32,765 ».

**Qui répond.** `POST /ask` → agent, route **`calcul`** : même chemin que la question simple (`search_filings`), mais le prompt demande en plus de montrer les valeurs, le calcul étape par étape, puis le résultat arrondi avec son unité.

## 5. Une comparaison entre deux années

![Comparaison : deux valeurs et l'écart](img/06-comparaison.png)

**Exemple.** « Comment le résultat net (net income) de 3M a-t-il évolué entre 2017 et 2018 ? »

**Ce qu'on voit.**

- le badge **Comparaison** et une phrase qui donne les deux valeurs et l'écart ;
- deux **cartes** `st.metric` : 2017 (4 858) et 2018 (5 349), avec l'écart en ambre (**+491, +10,1 %**) ;
- **deux citations** : `[3M, 2017, p. 40]` et `[3M, 2018, p. 42]`.

**Qui répond.** `POST /ask` → agent, route **`comparaison`** :

1. le modèle lit la **société** et la **métrique** dans la question ;
2. les années sont lues par expression régulière ;
3. l'outil MCP **`compare_years`** appelle **`get_financial_metric`** pour chaque année (qui appelle `search_filings` puis fait lire la valeur par le modèle) ;
4. l'écart et le pourcentage sont **calculés par le code**, et la phrase est **rédigée par le code** : le modèle ne refait jamais un calcul, les chiffres sont exacts.

Si une étape échoue (société inconnue, valeur introuvable, unités différentes), l'agent retombe sur le RAG classique : il y a toujours une réponse citée plutôt qu'une erreur.

**Surlignage.** Pour une comparaison, l'interface surligne les **valeurs exactes** renvoyées par l'agent (`comparison` dans la réponse de `/ask`), pas des chiffres devinés dans le texte.

> Le début de la phrase (« net income de 3M ») garde le terme anglais de la métrique : c'est la phrase composée par l'agent. Voir « Limites ».

## 6. Les citations et la page du rapport

![Un clic sur l'autre citation](img/07-citation-2018.png)

**Exemple.** Cliquer sur `[3M, 2018, p. 42]`.

**Ce qu'on voit.** Le panneau de droite change : la **page 42 du rapport 3M 2018**, avec la ligne du résultat net surlignée, et la fiche du document (société, année, type, page, chiffre surligné). Le bouton de la citation ouverte est plein. La première citation de chaque réponse s'ouvre toute seule.

**Qui répond.** `GET /page?doc_name=3M_2018_10K&page=42&highlight=5,349` (pas d'agent, pas de MCP) :

- l'API **ne lit que les documents de l'index** (`doc_name` n'est jamais utilisé comme chemin : pas de `../`) ;
- **PyMuPDF** rend la page en PNG et dessine un **aplat ambre translucide** sur les lignes qui contiennent le chiffre (celles que l'indexeur a découpées : un chiffre n'en marque pas un autre, « 32,765 » n'est pas cherché dans « 132,765 ») ;
- le PDF sur le disque n'est jamais modifié, et les pages rendues sont gardées en mémoire.

Le paramètre `highlight` peut être répété (`highlight=7,207&highlight=32,765`) : c'est ce qui permet de surligner les deux lignes d'une marge.

## 7. Agrandir la page

![La page en grand](img/08-agrandir.png)

Le bouton **Agrandir** (sous la page) ouvre la même image dans une fenêtre large, pour lire le tableau en détail. L'image est déjà chargée : aucun appel de plus à l'API.

## 8. Les questions de suivi

On les voit sous chaque réponse, dans « Pour aller plus loin » (voir la capture de la [question simple](#3-une-question-simple)). Ce sont des questions **sur la même société et l'année la plus récente de la réponse** : marge opérationnelle, résultat net, dépenses d'investissement, et une comparaison entre les deux années quand la société en a deux. Une question déjà posée n'est pas reproposée.

Un clic pose la question avec ses filtres. Elles sont calculées dans l'interface (`web/suggestions.py`) à partir du catalogue ; la réponse vient ensuite de `POST /ask`, par la route qui convient à la question.

## 9. Nouvelle question

![Retour à l'accueil, filtres gardés](img/09-nouvelle-question.png)

Le bouton **Nouvelle question** (barre latérale) efface la conversation et ramène à l'accueil, en **gardant les filtres** (ici la société 3M). Rien n'est envoyé à l'API : c'est l'interface seule.

## 10. Une question hors sujet

![Aucun passage trouvé](img/10-hors-sujet.png)

**Exemple.** « Quelle est la capitale de la France ? »

L'agent ne trouve aucun passage pertinent : il le dit, **sans appeler le modèle** (donc sans rien inventer), et ne cite aucune page. Le panneau de droite le précise : « Cette réponse ne cite aucune page du rapport. »

## 11. La barre latérale

![La barre latérale](img/13-barre-laterale.png)

Elle montre l'**état du système** en trois lignes : l'API (en ligne ou hors ligne), l'index (nombre de documents et de passages, ou « non construit »), et, dans la démonstration, **« Mode démo (LLM simulé) »** pour ne jamais prendre la démonstration pour le vrai système. Ce qui demande de l'attention est surligné en ambre.

**Qui répond.** `GET /health` : toujours 200, avec `status` (`ok` ou `degraded`), `index_loaded`, le nombre de documents et de passages (lus dans `manifest.json`). Une API sans index répond quand même : un conteneur ne redémarre pas en boucle.

## 12. Quand l'API s'arrête

L'interface ne plante jamais et n'affiche jamais de trace : toute panne devient un message en français avec la marche à suivre.

![L'API est arrêtée](img/11-api-arretee.png)

**Ce qu'on voit.** « Impossible de joindre l'API… Elle n'est probablement pas lancée », la commande à lancer, un bouton **Réessayer**, et la barre latérale qui passe à **« API hors ligne »**. Les filtres restent affichés (grisés), pour ne pas être perdus.

![Après la relance de l'API](img/12-reprise.png)

**Reprise.** Une fois l'API relancée, **Réessayer** pose la même question (sans la répéter dans l'historique) et tout redevient normal. Il n'y a rien à redémarrer côté interface.

Autres cas traités avec le même soin : index absent (503, avec les commandes pour le construire, sans avoir à relancer l'API ensuite), clé du modèle absente (503), question invalide (422), PDF ou page introuvable, image illisible.

---

## Ce qui est réel, ce qui est simulé

| | Démonstration (`scripts/demo.py`) | Avec les vrais rapports |
|---|---|---|
| Interface Streamlit, API FastAPI, rendu et surlignage des PDF | **réels** | réels |
| Agent LangGraph : routeur, graphe, filtrage des citations, `compare_years` | **réels** | réels |
| Modèle de langage | **simulé** (gabarits qui lisent les passages) | OpenAI, Groq, Mistral ou Ollama |
| Recherche | retriever **en mémoire** (mots communs) | BM25 + vecteurs, fusion RRF |
| Rapports | **6 PDF générés** : 3M, AMD, Apple (2 années chacun), états financiers aux chiffres des rapports annuels, mise en page simplifiée, mention « page générée pour la démonstration » sur chaque page | PDF FinanceBench |

Le faux modèle ne répond qu'aux questions sur le **chiffre d'affaires, le résultat d'exploitation, le résultat net, les dépenses d'investissement** et les **marges** de ces trois sociétés ; pour le reste, il le dit (« Mode démonstration : ce modèle simulé ne sait répondre qu'aux questions sur… »). Les rapports et les passages sont dans `src/fri/api/demo.py` : ajouter une société, c'est ajouter un tableau.

## Déroulé de démonstration (5 minutes)

1. **Accueil** : montrer les filtres liés (3M → 2017, 2018) et les trois exemples, un par route.
2. **Question simple** : cliquer l'exemple 1 ; montrer la citation, la page du rapport et le chiffre surligné ; **Agrandir**.
3. **Calcul** : exemple 2 ; les valeurs utilisées, le calcul, les **deux** lignes surlignées.
4. **Comparaison** : exemple 3 ; les deux cartes et l'écart ; cliquer l'autre citation pour voir l'autre page.
5. **Suivi** : cliquer une suggestion ; puis **Nouvelle question** (les filtres restent).
6. **Robustesse** : question hors sujet (« aucun passage ») ; arrêter l'API (`a` puis Entrée) → message clair ; la relancer → **Réessayer**.

Avant de présenter : `python scripts/demo.py --check` (une dizaine de secondes) confirme que l'API, les trois routes, la page PDF surlignée et les trois exemples de l'interface fonctionnent sur cette machine.

## Limites à connaître

- **Surlignage.** Le chiffre cherché dans le PDF est celui qui précède la citation dans la réponse (ou la valeur exacte d'une comparaison). Si le rapport l'écrit autrement (milliards, parenthèses), la page s'affiche sans surlignage. Les rapports réels pourront en montrer des cas : à vérifier avec le vrai index.
- **Termes anglais.** Les rapports sont en anglais : les questions proposées mettent le terme du rapport entre parenthèses (« chiffre d'affaires (total revenue) »), ce qui aide la recherche. Dans une comparaison, la phrase composée par l'agent garde la métrique telle que le modèle l'a nommée (« net income de 3M ») : un petit mélange de langues, côté agent.
- **Type de document.** Le filtre n'affine que les années proposées (voir [filtres](#2-les-filtres-liés)).
- **Pas d'authentification** : l'API et l'interface sont faites pour tourner en local ou derrière un accès contrôlé.
- **Rendu des PDF** : une page à la fois côté serveur (PyMuPDF n'est pas thread-safe) ; suffisant pour une démonstration, à revoir pour beaucoup d'utilisateurs.
