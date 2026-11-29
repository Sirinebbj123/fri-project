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
| [Unités : par action, pourcentages](#les-unités--dollars-par-action-pourcentages) | `POST /ask` (`comparison.year_a.unit`) | `comparaison` | `compare_years` |
| [Année lue dans le rapport suivant](#une-année-lue-dans-le-rapport-suivant) | `POST /ask` | `comparaison` | `compare_years` |
| [Filtre « type de document »](#le-filtre--type-de-document-) | `POST /ask` (`doc_type`) | selon la question | `search_filings` |
| [Citations et page du PDF](#6-les-citations-et-la-page-du-rapport) | `GET /page` | aucune | aucun |
| [Agrandir](#7-agrandir-la-page) | `GET /page` (image déjà chargée) | aucune | aucun |
| [Questions de suivi](#8-les-questions-de-suivi) | `POST /ask` au clic | selon la question | selon la question |
| [Nouvelle question](#9-nouvelle-question) | aucune (interface seule) | aucune | aucun |
| [Question sans réponse dans les rapports](#10-une-question-hors-sujet) | `POST /ask` | `simple` (sans appel au modèle) | `search_filings` |
| [API arrêtée](#12-quand-lapi-sarrête) | aucune | aucune | aucun |

### Comment l'agent choisit sa route

Le routeur n'appelle pas le modèle : il suit des **règles** (`classify_question`, `src/fri/agent/graph.py`).

- **deux années** citées dans la question → `comparaison`. Les années s'écrivent « 2018 », « FY2018 », « FY18 » ou « fiscal 2018 » (FinanceBench écrit presque toujours « FY2018 ») ;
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
- Ils sont transmis à l'agent (`company`, `year` et `doc_type` dans `POST /ask`), qui ne cherche que dans ces rapports.
- Le nom de la société n'a pas besoin d'être exact côté API : « 3M Company » ou « Apple Inc. » retrouvent `3M` et `APPLE` (les formes juridiques sont ignorées).

### Le filtre « type de document »

![Le filtre 10-Q](img/16-filtre-10q.png)

**Exemple.** Société **AMD**, type **10-Q**, puis « Quel est le chiffre d'affaires (total revenue) d'AMD en 2022 ? ».

**Ce qu'on voit.** La réponse vient du **rapport trimestriel** : 6 550 millions de dollars au 2e trimestre 2022, page 4 du 10-Q. La question rappelle ses filtres (« AMD · 10-Q ») et la fiche du document indique le type et le trimestre (« 10-Q · T2 »). Avec **10-K**, ou sans filtre de type, la même question donne le chiffre de l'exercice : 23 601 millions, page 51 du rapport annuel.

**Qui répond.** `POST /ask` avec `doc_type` (« 10-K », « 10-Q »… ; « 10K » est accepté, un type inconnu est refusé en 422). Le retriever filtre par type **avant** la recherche (`HybridRetriever.search(..., doc_type=...)`). L'agent ne transmet que la société et l'année à ses outils : l'API fait donc voyager le type dans une variable de contexte, le temps de la question (`src/fri/api/doc_type_filter.py`). Toutes les recherches de la question sont filtrées, y compris celles de `compare_years`.

Les exemples de l'accueil et les questions de suivi cherchent dans **tous les types** : ils remettent ce filtre à « Tous les types ».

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

**Exemple.** « Comment le chiffre d'affaires (total revenue) de 3M a-t-il évolué entre FY2017 et FY2018 ? » (le troisième exemple de l'accueil).

**Ce qu'on voit.**

- le badge **Comparaison** et une phrase qui donne les deux valeurs et l'écart ;
- une ligne qui dit de quoi on parle : société, métrique et **unité** (« 3M · total revenue · en millions de dollars ») ;
- deux **cartes** `st.metric` : 2017 (31 657 M$) et 2018 (32 765 M$), avec l'écart en ambre (**+1 108 M$, +3,5 %**) ;
- **deux citations** : `[3M, 2017, p. 40]` et `[3M, 2018, p. 42]`.

**Qui répond.** `POST /ask` → agent, route **`comparaison`** :

1. le modèle lit la **société** et la **métrique** dans la question ;
2. les années sont lues par expression régulière (« FY2017 » et « FY2018 » sont lus 2017 et 2018) ;
3. l'outil MCP **`compare_years`** appelle **`get_financial_metric`** pour chaque année (qui appelle `search_filings` puis fait lire la valeur par le modèle) ;
4. l'écart et le pourcentage sont **calculés par le code**, et la phrase est **rédigée par le code** : le modèle ne refait jamais un calcul, les chiffres sont exacts.

Si une étape échoue (société inconnue, valeur introuvable, unités différentes), l'agent retombe sur le RAG classique : il y a toujours une réponse citée plutôt qu'une erreur.

**Surlignage.** Pour une comparaison, l'interface surligne les **valeurs exactes** renvoyées par l'agent (`comparison` dans la réponse de `/ask`), pas des chiffres devinés dans le texte.

> La phrase est composée par l'agent : elle garde le terme anglais de la métrique et le nom anglais de l'unité (« total revenue de 3M : 31 657 USD millions »). Les cartes, elles, sont composées par l'interface, en français. Voir « Limites ».

### Les unités : dollars par action, pourcentages

![Un bénéfice par action](img/14-par-action.png)

**Exemple.** « Comment le bénéfice par action (diluted EPS) de 3M a-t-il évolué entre FY2017 et FY2018 ? »

**Ce qu'on voit.** Les cartes affichent **7,93 $** et **8,89 $**, l'écart **+0,96 $ (+12,1 %)**, et la ligne du dessus dit « en dollars par action ». Le chiffre surligné dans le rapport est « 7.93 », avec ses deux décimales.

**Qui répond.** L'agent renvoie l'unité de chaque valeur (`comparison.year_a.unit`) ; l'interface choisit l'affichage (`web/formatting.py`) :

| Unité de l'agent | Carte | Écart |
|---|---|---|
| `USD millions` | 32 765 M$ | +1 108 M$ (+3,5 %) |
| `USD per share` | 8,89 $ (toujours deux décimales) | +0,96 $ (+12,1 %) |
| `%` | 21,4 % | +2,5 pts (des points, jamais un « % de % ») |
| `millions of shares` | 1 630 M | +12 M (+0,7 %) |
| `ratio` | 1,5 | +0,2 (+15 %) |
| autre | l'unité telle que l'agent l'écrit | idem |

### Une année lue dans le rapport suivant

![2016 lu dans le rapport 2017](img/15-rapport-suivant.png)

**Exemple.** « Comment le chiffre d'affaires (total revenue) de 3M a-t-il évolué entre 2016 et 2017 ? » : il n'y a **pas de rapport 2016** dans l'index.

**Ce qu'on voit.** La comparaison se fait quand même : le 10-K 2017 donne aussi la colonne 2016. Les cartes portent les **exercices** (2016, 2017) ; la citation porte le **rapport lu** (`[3M, 2017, p. 40]`). Comme les deux valeurs viennent de la même page, il n'y a qu'**un** bouton de citation, et les deux chiffres sont surlignés sur cette page (« Surligné : 30,109 · 31,657 »).

**Qui répond.** `get_financial_metric` cherche d'abord dans le rapport de l'année, puis dans celui de l'année suivante. Si aucun des deux ne donne la valeur (2012, par exemple), l'agent retombe sur le RAG classique.

## 6. Les citations et la page du rapport

![Un clic sur l'autre citation](img/07-citation-2018.png)

**Exemple.** Cliquer sur `[3M, 2018, p. 42]`.

**Ce qu'on voit.** Le panneau de droite change : la **page 42 du rapport 3M 2018**, avec la ligne du chiffre d'affaires surlignée, et la fiche du document (société, année, type, page, chiffre surligné). Le bouton de la citation ouverte est plein. La première citation de chaque réponse s'ouvre toute seule.

**Qui répond.** `GET /page?doc_name=3M_2018_10K&page=42&highlight=32,765` (pas d'agent, pas de MCP) :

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

Autres cas traités avec le même soin : index absent (503, avec les commandes pour le construire, sans avoir à relancer l'API ensuite), clé du modèle absente (503), question ou type de document invalide (422), PDF ou page introuvable, image illisible.

---

## Ce qui est réel, ce qui est simulé

| | Démonstration (`scripts/demo.py`) | Avec les vrais rapports |
|---|---|---|
| Interface Streamlit, API FastAPI, rendu et surlignage des PDF | **réels** | réels |
| Agent LangGraph : routeur, graphe, filtrage des citations, `compare_years` | **réels** | réels |
| Modèle de langage | **simulé** (gabarits qui lisent les passages) | OpenAI, Groq, Mistral ou Ollama |
| Recherche | retriever **en mémoire** (mots communs) | BM25 + vecteurs, fusion RRF |
| Rapports | **7 PDF générés** : 3M, AMD, Apple (2 rapports annuels chacun) et un rapport trimestriel d'AMD (10-Q, 2e trimestre 2022), états financiers aux chiffres des rapports, mise en page simplifiée, mention « page générée pour la démonstration » sur chaque page | PDF FinanceBench |

Le faux modèle ne répond qu'aux questions sur le **chiffre d'affaires, le résultat d'exploitation, le résultat net, les dépenses d'investissement, le bénéfice par action** et les **marges** de ces trois sociétés ; pour le reste, il le dit (« Mode démonstration : ce modèle simulé ne sait répondre qu'aux questions sur… »). Comme un vrai tableau, chaque passage d'un rapport annuel donne aussi les deux exercices précédents de sa ligne. Les rapports et les passages sont dans `src/fri/api/demo.py` : ajouter une société, c'est ajouter un tableau.

## Déroulé de démonstration (5 minutes)

1. **Accueil** : montrer les filtres liés (3M → 2017, 2018) et les trois exemples, un par route.
2. **Question simple** : cliquer l'exemple 1 ; montrer la citation, la page du rapport et le chiffre surligné ; **Agrandir**.
3. **Calcul** : exemple 2 ; les valeurs utilisées, le calcul, les **deux** lignes surlignées.
4. **Comparaison** : exemple 3 (années « FY2017 » et « FY2018 ») ; les deux cartes en M$ et l'écart ; cliquer l'autre citation pour voir l'autre page.
5. **Unités et années** : taper la question sur le bénéfice par action (cartes en dollars), puis « … entre 2016 et 2017 » (2016 lu dans le rapport 2017, une seule citation, deux chiffres surlignés).
6. **Type de document** : **Nouvelle question** (les filtres restent), société AMD, type 10-Q, chiffre d'affaires 2022 → le trimestre ; repasser à « Tous les types » → l'exercice.
7. **Robustesse** : question hors sujet (« aucun passage ») ; arrêter l'API (`a` puis Entrée) → message clair ; la relancer → **Réessayer**.

Avant de présenter : `python scripts/demo.py --check` (une dizaine de secondes) confirme que l'API, les trois routes, une année lue dans le rapport suivant, une unité par action, le filtre par type de document, la page PDF surlignée et les trois exemples de l'interface fonctionnent sur cette machine.

## Limites à connaître

- **Surlignage.** Le chiffre cherché dans le PDF est celui qui précède la citation dans la réponse (ou la valeur exacte d'une comparaison). Si le rapport l'écrit autrement, la page s'affiche sans surlignage : c'est le cas d'un montant que l'agent a converti (« 3.2 billion » dans le rapport devient 3 200 millions) ou d'un pourcentage arrondi autrement. Les parenthèses des montants négatifs ne gênent pas. Pas encore vérifié sur les vrais rapports (il faut l'index et une clé API).
- **Termes anglais.** Les rapports sont en anglais : les questions proposées mettent le terme du rapport entre parenthèses (« chiffre d'affaires (total revenue) »), ce qui aide la recherche. Dans une comparaison, la phrase composée par l'agent garde la métrique telle que le modèle l'a nommée et le nom anglais de l'unité (« net income de 3M : 4 858 USD millions ») : un petit mélange de langues, côté agent. Les cartes de l'interface sont en français.
- **Société et année dans la question.** Pour une question simple ou un calcul, l'agent ne lit pas la société ni l'année dans la question : il cherche dans tout l'index, sauf si les filtres sont choisis. Les exemples et les suggestions posent donc toujours leurs filtres. Pour une comparaison, la société est lue dans la question.
- **Type de document.** Le filtre vaut pour la question posée à la main ; les exemples et les suggestions le remettent à « Tous les types ». Le trimestre (« T2 ») n'est connu que par le nom du fichier : deux 10-Q de la même année ont la même citation `[Société, Année, p. X]`, seul le panneau de droite les distingue.
- **Pas d'authentification** : l'API et l'interface sont faites pour tourner en local ou derrière un accès contrôlé.
- **Rendu des PDF** : une page à la fois côté serveur (PyMuPDF n'est pas thread-safe) ; suffisant pour une démonstration, à revoir pour beaucoup d'utilisateurs.
