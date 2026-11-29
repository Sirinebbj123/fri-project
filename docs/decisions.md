# Journal des décisions

| Date | Décision | Raison |
|---|---|---|
| 2026-11 | Python 3.11, LangChain + LangGraph, ChromaDB + BM25, FastAPI | Plan du projet |
| | Fournisseur LLM : à choisir (OpenAI, Groq, Mistral ou Ollama) | Selon les crédits disponibles |
| | Interface : Streamlit (Next.js si le temps le permet) | |
| 2026-11 | Parsing PDF avec PyMuPDF, pdfplumber en secours | PyMuPDF lit un 10-K de 160 pages en ~0,5 s contre ~30 s pour pdfplumber, avec le même texte |
| | Mode `layout` par défaut : lignes reconstruites à partir des coordonnées des mots | Les lignes des tableaux financiers restent entières (libellé + valeurs), utile pour BM25 et l'extraction de métriques |
| | Numéro de page 1-indexé, jamais renuméroté (pages vides ignorées sans décalage) | La citation `[Société, Année, p. X]` doit pointer la bonne page ; FinanceBench `evidence_page_num` = `page - 1` |
| | Retrait des en-têtes / pieds de page répétés : optionnel (`strip_boilerplate`) | Garder le texte fidèle par défaut ; à activer à l'indexation si le benchmark montre un gain |
| | Détection des colonnes de texte par gouttière verticale, avec garde-fous « texte courant » | Lire une page en deux colonnes dans le bon ordre sans jamais casser une ligne de tableau (12 pages changées sur 5 194) |
| | Tableaux reconstruits à partir des mots (libellé + nombres alignés à droite), pas avec `find_tables()` | `find_tables()` colle les mots et coupe les nombres sur les PDF FinanceBench |
| | Cache JSONL des pages, clé = SHA-256 du PDF + options + `CACHE_VERSION` | Ne pas reparser les PDF à chaque indexation, sans risque de relire un cache périmé |
| 2026-11 | Agent v1 : graphe LangGraph `retrieve -> answer`, routage repoussé à la tâche 4 | Avoir une réponse citée de bout en bout avant d'ajouter calcul et comparaison |
| | L'agent appelle `search_filings`, la même fonction que l'outil MCP | Un seul chemin de recherche à tester et à évaluer |
| | Retriever remplaçable (`set_retriever`) + retriever de démo en mémoire | Avancer sur l'agent et le MCP sans attendre l'index ; tests sans index ni clé API |
| | Citations filtrées : seules celles qui pointent vers un passage fourni sont gardées | Une page inventée par le LLM ne doit jamais apparaître comme source |
| | `mcp>=1.2,<2` | `FastMCP` a été renommé `MCPServer` dans `mcp` 2.x |
| 2026-11 | Routeur par règles (années + mots-clés), pas par LLM | Gratuit, instantané et testable ; on passera au LLM si l'évaluation montre trop d'erreurs |
| | Valeurs extraites par le LLM en JSON (`value`, `unit`, `passage`), converties en millions de dollars | Comparer des valeurs dans la même unité ; la citation pointe le passage d'où vient le chiffre |
| | Réponse de comparaison rédigée par le code à partir de `compare_years` | Écart et pourcentage exacts, jamais recalculés par le LLM |
| | Repli sur le RAG classique quand la comparaison échoue | Toujours donner une réponse citée plutôt qu'une erreur |
| 2026-11 | Chunks de 800 caractères, chevauchement 100, jamais à cheval sur deux pages | La page du chunk est toujours la page citée ; les lignes de tableau restent entières |
| | Découpage maison (paragraphe > ligne > phrase > mot), sans LangChain | Même principe que `RecursiveCharacterTextSplitter`, sans dépendance de plus ni surprise de version |
| | En-tête `Société Année Type` ajouté au texte indexé, pas au texte cité | Aide BM25 et les embeddings quand la question nomme la société sans filtre |
| | Embeddings calculés par nous, `embedding_function=None` dans Chroma, distance cosinus | Même modèle garanti à l'indexation et à la recherche ; Chroma ne télécharge jamais son modèle par défaut |
| | Modèle d'embeddings lu dans `manifest.json` au chargement | Changer `EMBEDDING_MODEL` sans réindexer ne casse pas la recherche |
| | BM25 reconstruit au chargement depuis `chunks.jsonl`, pas de pickle | Quelques secondes, lisible, pas de souci de version de `rank_bm25` ni de pickle à charger |
| | Société comparée en forme normalisée (`company_key`) | `American Express` (questions) = `AMERICANEXPRESS` (noms des PDF) |
| | Reranker `bge-reranker-base` sur 20 candidats, désactivé par défaut | ~1 Go et lent sur CPU ; on l'active si l'évaluation montre un gain |
| 2026-11 | `_load_index_retriever()` renvoie `HybridRetriever.load()` ; index absent = pas de `manifest.json` | Un index à moitié construit n'est jamais chargé |
| | Le serveur MCP charge l'index et le modèle au démarrage, et démarre quand même si l'index manque | Premier appel rapide dans Claude Desktop ; erreur visible dans les logs, message clair dans l'outil |
| | `DATA_DIR` / `INDEX_DIR` relatifs résolus depuis la racine du dépôt | Claude Desktop lance le serveur depuis un autre dossier que le dépôt |
| 2026-11 | Évaluation sur les seules questions dont le document est indexé ; rangs comptés en pages distinctes du bon document | Ne pas compter comme ratée une question dont le PDF n'est pas dans l'index ; plusieurs chunks d'une page = une page |
| | Filtres société + année du document activés par défaut pendant l'évaluation, `--no-filters` en option | Même situation que l'utilisateur qui choisit la société dans l'interface |
| | Un seul appel au juge par question : exactitude + fidélité en JSON | Deux fois moins d'appels à l'API ; verdict illisible = faux |
| | CSV de génération écrit question par question, reprise automatique | Les quotas des API gratuites coupent souvent les longues séries |
| | Split train / test par société (30 % en test, graine 42), calculé sur les 150 questions | Le modèle fine-tuné ne voit jamais les rapports du test ; split stable quel que soit l'index |
| | Fine-tuning sur le texte des pages de preuve FinanceBench, `MultipleNegativesRankingLoss` | Paires positives fiables sans annotation ; négatifs gratuits dans le paquet |

 wahbi
| 2026-11 | API : `POST /ask` appelle le graphe LangGraph, construit une seule fois (verrou) ; index, paquet ou clé du LLM absents = 503 qui dit quoi faire, jamais mis en cache | Les requêtes suivantes réessaient : inutile de relancer l'API après `python -m fri.ingestion.indexer` |
| | `GET /health` répond toujours 200 (`ok` ou `degraded`) | Un index absent ne doit pas faire redémarrer un conteneur en boucle |
| | `GET /companies` lit `manifest.json`, mis en cache tant que le fichier ne change pas | Un `--update` de l'index est vu sans redémarrer l'API |
| | `GET /page` ne lit que les documents du manifeste ; `doc_name` n'est jamais utilisé comme chemin | Pas de traversée de dossier (`../`) |
| | Surlignage = lignes de l'indexeur (`group_rows`), un seul aplat ambre translucide ; « 32,765 » n'est pas cherché dans « 132,765 » | La ligne surlignée est celle qui a été indexée et citée ; un nombre n'en marque pas un autre |
| | `POST /ask` renvoie aussi `comparison` (valeurs et écart) | L'interface affiche les valeurs avec `st.metric` sans relire le texte de la réponse |
| | Interface : thème dans `.streamlit/config.toml`, polices IBM Plex hébergées (`web/static/fonts`, licence OFL), CSS limité à ce que le thème ne sait pas faire | Pas de CDN pendant une démonstration ; un seul accent ambre |
| | Filtres gardés dans un dictionnaire de session, recalés sur les widgets à chaque exécution | Streamlit oublie l'état d'un widget quand on change de page |
| | ~~Le filtre « type de document » restreint seulement les années proposées~~ (remplacé : voir « `POST /ask` accepte `doc_type` ») | L'API et l'agent ne filtraient alors que par société et par année |
| | Exemples en français avec le terme anglais du rapport entre parenthèses (« chiffre d'affaires (total revenue) ») | Les rapports sont en anglais : le mot du rapport aide BM25 et les embeddings |
| 2026-11 | Démonstration hors ligne : `python scripts/demo.py` lance la vraie API (`fri.api.demo` : faux LLM, PDF générés, retriever en mémoire) et la vraie interface | Une démonstration de secours pour la présentation, sans clé API ni index ; `--check` la vérifie en une dizaine de secondes et la CI la lance |
| | Le faux LLM ne remplace que le modèle : le graphe LangGraph, le routeur et `compare_years` tournent pour de vrai ; un test relie ses phrases-repères aux prompts de l'agent | Si l'agent change ses prompts, la démonstration ne se tait pas : le test échoue |
| | L'interface affiche « Mode démo (LLM simulé) » quand `FRI_DEMO=1` ; chaque PDF généré porte « page générée pour la démonstration » | Ne jamais présenter la démonstration comme le vrai système |
| | Ports de la démonstration : 8000 et 8501 s'ils sont libres, sinon les suivants (et le script le dit) | Ne dérange pas une API ou une interface déjà lancée ; touche `a` + Entrée pour arrêter / relancer l'API et montrer le message d'erreur |
| | `GET /page` accepte plusieurs `highlight` ; une page citée plusieurs fois surligne chacun de ses chiffres | Une marge cite deux lignes de la même page (résultat d'exploitation, chiffre d'affaires) : les deux sont à voir |
| | Une question qui échoue faute d'API compte comme une sonde ratée (barre latérale « hors ligne », filtres grisés mais gardés) | « API en ligne » à côté de « Impossible de joindre l'API » serait absurde ; les filtres ne doivent pas se perdre pendant une panne |
| | Citations : boutons à leur largeur naturelle (`st.container(horizontal=True)`), jamais coupées dans le texte | Lisibles quelle que soit la largeur de la colonne |
| 2026-11 | `POST /ask` accepte `doc_type` ; l'API le transmet au retriever par une variable de contexte et une enveloppe du retriever (`fri.api.doc_type_filter`) | Le retriever filtre par type depuis la correction du rôle 1, mais l'état de l'agent n'a que société et année : le filtre de l'interface filtre vraiment, sans toucher à l'agent ; à supprimer si `AgentState` gagne `doc_type` |
| | `doc_type` est appliqué aux questions posées à la main ; les exemples et les suggestions cherchent dans tous les types | Un exemple doit toujours trouver sa réponse, quel que soit le filtre laissé avant |
| | Les cartes de comparaison affichent l'unité renvoyée par l'agent : M$, $ par action (deux décimales), %, écart en points entre deux pourcentages ; unité inconnue affichée telle quelle | Un bénéfice par action de 8,89 $ ne doit pas devenir « 9 M$ » ; une marge qui passe de 20 % à 22 % gagne 2 points, pas 10 % |
| | Une citation renvoyée deux fois n'a qu'un bouton, et la page surligne les deux valeurs | `compare_years` peut lire deux exercices dans le même rapport (2016 et 2017 dans le 10-K 2017) |
| | Les cartes portent l'exercice de la donnée, la citation et le panneau portent le rapport lu | Les deux diffèrent quand une année est lue dans le rapport suivant ; chacun dit vrai |
| | L'exemple de comparaison écrit ses années « FY2017 » ; les suggestions gardent « 2017 » | Montrer les deux écritures que le routeur lit depuis sa correction |
| | `GET /companies` renvoie le trimestre d'un 10-Q ; `web/formatting.company_key` ignore les formes juridiques comme le retrieval | Fiche du document « 10-Q · T2 » ; une seule règle pour rapprocher les noms de sociétés |
| | Démonstration : un 10-Q (AMD, 2e trimestre 2022), une ligne « bénéfice par action », et les exercices précédents dans chaque passage annuel | Sans eux, ni le filtre par type, ni les unités, ni la lecture dans le rapport suivant ne se voient hors ligne ; `--check` les vérifie |
| | Les contournements gardés : filtres société / année posés par les exemples et les suggestions, graphe construit une seule fois par l'API | L'agent ne lit toujours pas société et année dans la question pour les routes simple et calcul, et `fri.agent.graph.ask` reconstruit le graphe à chaque appel : rien à retirer côté API |

 main
