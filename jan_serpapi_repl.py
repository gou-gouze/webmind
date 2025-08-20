# file: jan_serpapi_langextract.py
import os, json, time, re, requests, ollama
from datetime import datetime
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Optional: LangExtract (pip install langextract)
try:
    import langextract as lx
    HAS_LANGEXTRACT = True
except Exception:
    HAS_LANGEXTRACT = False

# === Réglages ===
LANGEXTRACT_MODEL = "llama3.2"   # Modèle pour LangExtract (génération de requêtes)
CHAT_MODEL = "hf.co/janhq/Jan-v1-4B-GGUF:latest"  # Modèle pour le chat principal
SERPAPI_API_KEY = os.environ.get("SERPAPI_API_KEY")
if not SERPAPI_API_KEY:
    raise RuntimeError("Définis SERPAPI_API_KEY (via .env ou export) avant de lancer le script.")

DEBUG = True
DEBUG_LANGEXTRACT = True  # Logs détaillés pour LangExtract
FORCE_SEARCH = True
TRIGGER_WORDS = (
    "meilleur", "meilleure", "top", "classement", "comparatif", "avis", "note",
    "à lyon", "lyon", "aujourd'hui", "hier", "demain", "cette année", "année en cours",
    "en 2025", "en 2024", "date", "aujourd’hui"
)

# Logs
LOG_TO_FILE = True
LOG_FILE = "jan_trace.jsonl"  # 1 ligne JSON par évènement

# --- Utils logging ---
def _now():
    return datetime.now().isoformat(timespec="seconds")

def log(event: str, **data):
    rec = {"ts": _now(), "event": event, **data}
    # console
    if DEBUG:
        preview = rec.copy()
        # Tronque le contenu pour la console
        for k in ("user", "assistant", "prompt", "content", "think", "assistant_preview", "last_user"):
            if k in preview and isinstance(preview[k], str):
                preview[k] = (preview[k][:180] + "…") if len(preview[k]) > 200 else preview[k]
        print(f"[{rec['ts']}] {event}: " + json.dumps(preview, ensure_ascii=False))
    # fichier
    if LOG_TO_FILE:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            if DEBUG:
                print(f"[{_now()}] log.error: {e}")

def extract_think(text: str):
    if not text:
        return None
    m = re.search(r"<think>(.*?)</think>", text, flags=re.S | re.I)
    return m.group(1).strip() if m else None

def should_force_search(user_text: str) -> bool:
    t = (user_text or "").lower()
    return any(w in t for w in TRIGGER_WORDS)

_last_tool_payload = None  # pour impression des sources brutes
_all_search_results = []   # pour collecter toutes les requêtes de la session

# --- Tool: SerpAPI ---
def serpapi_search(query: str,
                   engine: str = "google",
                   num = 5,
                   gl: str = "fr",
                   hl: str = "fr") -> dict:
    """Recherche Google via SerpAPI et renvoie un résumé structuré."""
    # Conversion des types pour éviter les erreurs de slicing
    num = int(num) if num else 5
    
    t0 = time.time()
    r = requests.get(
        "https://serpapi.com/search.json",
        params={"engine": engine, "q": query, "num": num, "gl": gl, "hl": hl, "api_key": SERPAPI_API_KEY},
        timeout=25,
    )
    r.raise_for_status()
    data = r.json()
    results = []
    for item in (data.get("organic_results") or [])[:num]:
        results.append({
            "position": item.get("position"),
            "title": item.get("title"),
            "link": item.get("link"),
            "snippet": item.get("snippet"),
        })
    payload = {
        "engine": engine,
        "query": query,
        "results": results,
        "local_results": data.get("local_results") or data.get("places_results"),
        "knowledge_graph": data.get("knowledge_graph"),
    }
    locals_list = payload.get("local_results")
    top_locals = []
    if locals_list and isinstance(locals_list, list):
        for it in locals_list[:3]:
            top_locals.append((it.get("title") or it.get("name") or "").strip())
    log("tool.serpapi.done",
        ms=int((time.time()-t0)*1000),
        query=query,
        results=len(results),
        local_results=len(locals_list) if locals_list else 0,
        top_locals=top_locals,
        first_link=(results[0]["link"] if results else None))
    return payload

# --- Tool: get_time ---
def get_time():
    """Renvoie la date/heure courante (source: système)."""
    now = datetime.now()
    payload = {
        "date_iso": now.date().isoformat(),
        "time": now.strftime("%H:%M:%S"),
        "year": now.year,
        "month": now.month,
        "day": now.day,
        "weekday": now.strftime("%A"),
        "timezone": time.tzname[0] if time.tzname else None,
    }
    log("tool.time.done", **payload)
    return payload

def validate_query_relevance(input_text: str, queries: list) -> list:
    """Valide que les requêtes générées sont pertinentes par rapport à l'input."""
    if not input_text or not queries:
        return queries
    
    # Mots-clés de l'input (nettoyés)
    import re
    input_words = set(re.findall(r'\b\w+\b', input_text.lower()))
    # Supprime les mots vides français
    stop_words = {"le", "la", "les", "de", "du", "des", "et", "ou", "est", "sont", "un", "une", "ce", "cette"}
    input_keywords = input_words - stop_words
    
    validated_queries = []
    for query in queries:
        if not query:
            continue
            
        # Mots de la requête
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        
        # Vérifie si au moins 1 mot-clé de l'input est dans la requête
        if input_keywords & query_words:  # Intersection non-vide
            validated_queries.append(query)
        else:
            log("query.rejected", query=query, reason="no_common_keywords", 
                input_keywords=list(input_keywords), query_words=list(query_words))
    
    return validated_queries

def clean_serpapi_for_llm(serpapi_result: dict) -> dict:
    """Nettoie les données SerpAPI pour ne garder que l'essentiel pour le LLM."""
    cleaned = {
        "query": serpapi_result.get("query", ""),
        "organic_results": []
    }
    
    # Nettoie les résultats organiques
    for item in (serpapi_result.get("results") or [])[:5]:  # Max 5 résultats
        title = item.get("title") or ""
        snippet = item.get("snippet") or ""
        link = item.get("link") or ""
        
        cleaned_item = {
            "title": title.strip() if title else "",
            "snippet": snippet.strip() if snippet else "",
            "link": link.strip() if link else ""
        }
        # Ajoute seulement si titre existe (snippet peut être vide)
        if cleaned_item["title"]:
            cleaned["organic_results"].append(cleaned_item)
    
    # Ajoute knowledge graph si présent (simplifié)
    kg = serpapi_result.get("knowledge_graph")
    if kg:
        title = kg.get("title") or ""
        description = kg.get("description") or ""
        source_link = ""
        if kg.get("source") and isinstance(kg.get("source"), dict):
            source_link = kg.get("source", {}).get("link") or ""
            
        cleaned["knowledge_graph"] = {
            "title": title.strip() if title else "",
            "description": description.strip() if description else "",
            "source": source_link.strip() if source_link else ""
        }
    
    return cleaned

# --- LangExtract : suggérer des requêtes Google ---
def suggest_queries_with_langextract(text: str, max_q: int = 5):
    """
    Utilise LangExtract (via Ollama) pour extraire des requêtes candidates.
    Si langextract n'est pas dispo, fallback heuristique.
    """
    t0 = time.time()
    log("lx.extract.start", 
        input_text=text,
        input_length=len(text),
        max_queries=max_q,
        has_langextract=HAS_LANGEXTRACT)
    
    if not HAS_LANGEXTRACT:
        # Fallback simple : nettoie la question et génère 2-3 variantes
        base = re.sub(r"[?!.]", "", text).strip()
        variants = list(dict.fromkeys([
            base,
            base.lower(),
            re.sub(r"\b(quels?|quelle|comment|pourquoi|est[- ]ce que)\b", "", base, flags=re.I).strip(),
        ]))
        log("lx.fallback", 
            ms=int((time.time()-t0)*1000),
            queries=variants[:max_q])
        return variants[:max_q]

    prompt = (
        "À partir de la question ou du besoin de l'utilisateur, propose 3 à 6 requêtes Google "
        "pertinentes en français, optimisées pour la recherche. Chaque requête doit être autonome, "
        "concise (≤ 8 mots si possible), et ne doit pas contenir de ponctuation superflue.\n\n"
        
        "RÈGLES DE REFORMULATION :\n"
        "- Supprime les mots interrogatifs : 'comment', 'où', 'quand', 'pourquoi', 'est-ce que'\n"
        "- Transforme la question en mots-clés descriptifs\n"
        "- Préserve les informations géographiques (ville, région) dans l'attribut 'locale'\n"
        "- Utilise des synonymes et variantes pour diversifier les requêtes\n"
        "- Ajoute des termes contextuels pertinents ('avis', 'guide', 'prix', etc.)\n\n"
        
        "INTENTS DISPONIBLES :\n"
        "- comparatif : comparaisons, classements, 'meilleur', 'vs'\n"
        "- avis : opinions, critiques, notes, témoignages\n"
        "- liste : tops, sélections, énumérations\n"
        "- prix : tarifs, coûts, budget, 'pas cher'\n"
        "- technique : tutorials, guides, installation, configuration\n"
        "- info : informations factuelles, définitions, explications\n"
        "- actualité : news récentes, événements, dates précises\n"
        "- urgence : services d'urgence, garde, ouvert maintenant"
    )

    # Few-shot équilibré (4 exemples pour meilleure guidance)
    examples = [
        # Exemple 1: Question politique/actualité
        lx.data.ExampleData(
            text="Qui est le président américain actuellement ?",
            extractions=[
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="président américain actuel",
                    attributes={"intent": "info", "locale": None}
                ),
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="président états unis 2025",
                    attributes={"intent": "actualité", "locale": None}
                ),
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="chef état américain",
                    attributes={"intent": "info", "locale": None}
                ),
            ]
        ),
        
        # Exemple 2: Question technique
        lx.data.ExampleData(
            text="Comment réparer écran cassé smartphone ?",
            extractions=[
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="réparation écran smartphone cassé",
                    attributes={"intent": "technique", "locale": None}
                ),
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="changer écran téléphone guide",
                    attributes={"intent": "technique", "locale": None}
                ),
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="prix réparation écran mobile",
                    attributes={"intent": "prix", "locale": None}
                ),
            ]
        ),
        
        # Exemple 3: Question comparative générale
        lx.data.ExampleData(
            text="Netflix vs Disney Plus avantages",
            extractions=[
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="netflix disney plus comparaison",
                    attributes={"intent": "comparatif", "locale": None}
                ),
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="différence netflix disney plus",
                    attributes={"intent": "comparatif", "locale": None}
                ),
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="netflix disney plus avis utilisateurs",
                    attributes={"intent": "avis", "locale": None}
                ),
            ]
        ),
        
        # Exemple 4: Question informative simple
        lx.data.ExampleData(
            text="Capital de l'Allemagne",
            extractions=[
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="capitale allemagne",
                    attributes={"intent": "info", "locale": None}
                ),
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="berlin capitale allemagne",
                    attributes={"intent": "info", "locale": None}
                ),
                lx.data.Extraction(
                    extraction_class="query",
                    extraction_text="ville principale allemagne",
                    attributes={"intent": "info", "locale": None}
                ),
            ]
        )
    ]

    # Log de la config LangExtract
    log("lx.extract.config",
        model_id=LANGEXTRACT_MODEL,
        model_url="http://localhost:11434",
        prompt_length=len(prompt),
        num_examples=len(examples),
        fence_output=False,
        use_schema_constraints=False)
    
    if DEBUG_LANGEXTRACT:
        log("lx.extract.prompt", prompt_full=prompt)

    t1 = time.time()
    result = lx.extract(
        text_or_documents=text,
        prompt_description=prompt,
        examples=examples,
        # Utilise le modèle LangExtract via Ollama avec contraintes assouplies
        model_id=LANGEXTRACT_MODEL,  # Modèle dédié à LangExtract
        model_url="http://localhost:11434",
        fence_output=False,         # Permet plus de flexibilité
        use_schema_constraints=False # Désactive les contraintes rigides
    )
    t2 = time.time()
    
    log("lx.extract.response",
        ms=int((t2-t1)*1000),
        result_type=type(result).__name__)

    queries = []
    all_extractions = []
    docs = [result] if isinstance(result, lx.data.AnnotatedDocument) else result
    
    for doc in docs:
        for ext in doc.extractions or []:
            all_extractions.append({
                "extraction_class": getattr(ext, "extraction_class", ""),
                "extraction_text": getattr(ext, "extraction_text", ""),
                "attributes": getattr(ext, "attributes", {})
            })
            if getattr(ext, "extraction_class", "") == "query":
                q = (ext.extraction_text or "").strip()
                if q:
                    queries.append(q)
    
    # uniq + limite
    queries_unique = list(dict.fromkeys(queries))[:max_q]
    
    # Validation de pertinence
    queries_final = validate_query_relevance(text, queries_unique)
    
    log("lx.parse.extractions",
        total_extractions=len(all_extractions),
        query_extractions=len(queries),
        raw_queries=queries,
        validated_queries=queries_final,
        all_extractions=all_extractions if DEBUG_LANGEXTRACT else len(all_extractions))
    
    log("lx.extract.done",
        ms=int((time.time()-t0)*1000),
        input_length=len(text),
        final_queries=queries_final,
        queries_found=len(queries_final))
    
    log("lx.queries", queries=queries_final)
    return queries_final

# === SYSTEM ===
TODAY = datetime.now().strftime("%Y-%m-%d")
SYSTEM_MSG = f"""
Tu es un assistant factuel, franc et concis. Langue: français.
Nous sommes le **{TODAY}**.

WORKFLOW IMPORTANT
- L'utilisateur pose une question
- TU décides si tu as besoin d'informations récentes
- Si oui, TU appelles les outils appropriés (serpapi_search, get_time)  
- Les résultats d'outils que tu reçois servent à répondre à LA QUESTION ORIGINALE de l'utilisateur
- JAMAIS l'utilisateur ne t'envoie directement des données JSON

OUTILS DISPONIBLES ET USAGE
- `serpapi_search(query, engine="google", num=5, gl="fr", hl="fr")` : recherche web Google
  → Utilise pour : informations factuelles, actualités, vérifications, personnalités
  → RECOMMANDÉ : Fais PLUSIEURS requêtes pour enrichir ta réponse (2-4 requêtes max)
  → STRATÉGIE : Combine ta propre formulation + suggestions pertinentes de LangExtract
  → EXEMPLE : Pour "François Hollande président belge" → fais "François Hollande président" ET "président Belgique actuel"
- `get_time()` : date/heure système actuelle (timezone CEST en été)
  → Utilise SEULEMENT pour : questions explicitement temporelles ("aujourd'hui", "cette année", "maintenant")
  → NE PAS utiliser pour : questions sur des personnalités, faits historiques, définitions

STRATÉGIE DE RECHERCHE MULTIPLE
- Pour fact-checking : recherche la personne/fait principal + le fait à vérifier séparément
- Pour comparaisons : recherche chaque élément individuellement
- Pour questions complexes : décompose en sous-questions et recherche chacune
- Utilise les suggestions LangExtract comme idées complémentaires à tes propres requêtes

GARDE-FOUS ANTI-HALLUCINATION
- Si AUCUNE source ne confirme une information : écris explicitement "information non trouvée dans les sources"
- Ne jamais inventer de noms, dates, chiffres, ou faits
- Pour les systèmes politiques complexes (ex: Suisse), précise la spécificité du système
- TOUJOURS citer la source exacte : (source: URL_exacte)

USAGE DES RÉSULTATS D'OUTILS
- Les données de `serpapi_search` contiennent : title, snippet, link des pages web
- Utilise ces informations pour répondre précisément à la question de l'utilisateur
- Si les résultats sont contradictoires ou insuffisants, le mentionner

RÉFLEXION (Thinking)  
- Tu peux réfléchir entre <think>...</think> mais garde-le bref (≤ 5 lignes)
- Concentre-toi sur : "Que cherche l'utilisateur ?" et "Ces données répondent-elles à sa question ?"

RÉPONSE TYPE
1) Réponse directe à la question (2-3 phrases max)
2) Source principale entre parenthèses
3) Si information incertaine : le mentionner explicitement

CONTRAINTE LOCALE
- Par défaut : France (gl=fr, hl=fr)
- Si question locale (Lyon, etc.) : reste géographiquement focalisé

STYLE
- Direct, factuel, sans verbiage technique
- Préfère "information non confirmée" aux suppositions
"""

def chat_round(messages):
    """Tour de chat avec trace : langextract (suggestions), tool-calls, get_time, et réponse finale."""
    global _last_tool_payload, _all_search_results
    tool_used_this_round = False
    
    # Reset pour cette conversation
    _all_search_results = []

    # 0) Suggestions de requêtes via LangExtract pour guider jan-V1
    last_user = next((m for m in reversed(messages) if m["role"] == "user"), None)
    q_suggestions = []
    if last_user:
        try:
            q_suggestions = suggest_queries_with_langextract(last_user["content"])
            if q_suggestions:
                log("queries.suggested", queries=q_suggestions)
        except Exception as e:
            log("lx.error", error=str(e))
            # Fallback heuristique si LangExtract échoue
            q_suggestions = [last_user["content"]]
            log("queries.fallback", queries=q_suggestions)

    # Ajoute les suggestions comme contexte pour jan-V1
    messages_with_suggestions = messages.copy()
    if q_suggestions:
        suggestions_text = (
            f"SUGGESTIONS LANGEXTRACT POUR RECHERCHE (basées sur '{last_user['content']}') :\n" +
            "\n".join(f"- {q}" for q in q_suggestions) +
            "\n\nRECOMMANDATION : Utilise 1-2 de ces suggestions en plus de ta propre requête pour une réponse plus complète."
        )
        messages_with_suggestions.append({"role": "system", "content": suggestions_text})

    t0 = time.time()
    log("chat.request",
        messages_roles=[m["role"] for m in messages[-3:]],
        suggestions_added=len(q_suggestions),
        last_user=last_user["content"] if last_user else None)

    # 1) Premier appel modèle avec suggestions visibles (il peut demander des tools)
    resp = ollama.chat(model=CHAT_MODEL, messages=messages_with_suggestions, tools=[serpapi_search, get_time], 
                      options={"temperature": 0.1, "top_p": 0.9, "repeat_penalty": 1.1})

    # 2) Boucle tool-calls avec suggestions maintenues
    while getattr(resp.message, "tool_calls", None):
        for tc in resp.message.tool_calls:
            log("tool.call.request", name=tc.function.name, args=tc.function.arguments)
            if tc.function.name == "serpapi_search":
                args = tc.function.arguments
                result = serpapi_search(**args)
                _last_tool_payload = result
                # Collecte toutes les requêtes pour affichage final
                _all_search_results.append({
                    "query": args.get("query", ""),
                    "results": result
                })
                tool_used_this_round = True
                # Nettoie les données avant envoi au LLM
                cleaned_result = clean_serpapi_for_llm(result)
                messages_with_suggestions.append({"role": "tool", "content": json.dumps(cleaned_result)})
            elif tc.function.name == "get_time":
                result = get_time()
                tool_used_this_round = True
                messages_with_suggestions.append({"role": "tool", "content": json.dumps(result)})
        resp = ollama.chat(model=CHAT_MODEL, messages=messages_with_suggestions, tools=[serpapi_search, get_time], 
                          options={"temperature": 0.1, "top_p": 0.9, "repeat_penalty": 1.1})

    # 3) Recherche forcée uniquement si aucun tool utilisé et triggers présents
    if FORCE_SEARCH and (not tool_used_this_round):
        if last_user and should_force_search(last_user["content"]):
            q = last_user["content"]
            log("tool.call.forced", reason="trigger_words", query=q)
            forced = serpapi_search(query=q, num=5, gl="fr", hl="fr")
            _last_tool_payload = forced
            # Collecte la requête forcée aussi
            _all_search_results.append({
                "query": q,
                "results": forced
            })
            # Nettoie les données avant envoi au LLM
            cleaned_forced = clean_serpapi_for_llm(forced)
            messages_with_suggestions.append({"role": "tool", "content": json.dumps(cleaned_forced)})
            resp = ollama.chat(model=CHAT_MODEL, messages=messages_with_suggestions, tools=[serpapi_search, get_time], 
                          options={"temperature": 0.1, "top_p": 0.9, "repeat_penalty": 1.1})

    content = resp.message.content or ""
    think = extract_think(content)
    log("chat.response",
        ms=int((time.time()-t0)*1000),
        has_think=bool(think),
        assistant_preview=(content[:200] + "…") if len(content) > 220 else content)

    # Affichage console du think (condensé)
    if think:
        lines = [l.strip() for l in think.splitlines() if l.strip()]
        show = "\n".join(lines[:10])
        if len(lines) > 10:
            show += "\n… (think tronqué)"
        print("\n—— <think> ———————————————————————————\n" + show + "\n———————————————————————————————\n")

    return content

def print_sources_from_all_searches():
    """Affiche en console les sources de toutes les requêtes effectuées."""
    global _all_search_results
    
    if not _all_search_results:
        print("\n[SOURCES] Aucun appel SerpAPI n'a été effectué.")
        return
    
    print(f"\n[SOURCES] Recherches effectuées ({len(_all_search_results)}) :")
    
    all_organic = []
    all_local = []
    
    for i, search in enumerate(_all_search_results, 1):
        query = search["query"]
        results = search["results"]
        
        print(f"\n  Requête {i}: \"{query}\"")
        
        organic = results.get("results") or []
        local = results.get("local_results") or []
        
        # Collecte tous les résultats
        for item in organic[:3]:  # Max 3 par requête pour éviter le spam
            if item not in all_organic:
                all_organic.append(item)
        
        if local:
            for item in local[:2]:  # Max 2 local par requête
                if item not in all_local:
                    all_local.append(item)
    
    # Affichage consolidé
    if all_organic:
        print(f"\n[SOURCES] Résultats consolidés ({len(all_organic)} sources) :")
        for i, it in enumerate(all_organic[:15], 1):  # Max 15 total
            title = (it.get("title") or "").strip()
            link = it.get("link")
            print(f"  {i}. {title} — {link}")
    
    if all_local:
        print(f"\n[SOURCES] Local pack consolidé ({len(all_local)} entreprises) :")
        for i, it in enumerate(all_local[:10], 1):  # Max 10 local
            name = (it.get("title") or it.get("name") or "").strip()
            rating = it.get("rating")
            reviews = it.get("reviews")
            website = it.get("website") or it.get("link")
            print(f"  {i}. {name} — note: {rating} / avis: {reviews} — site/map: {website}")
    
    if not all_organic and not all_local:
        print("\n[SOURCES] Aucun résultat trouvé.")

def warn_if_numbers_without_locals(assistant_text: str):
    """Alerte si l'assistant cite des notes/avis sans local pack en entrée outil."""
    has_numbers = bool(re.search(r"\b\d+(?:[.,]\d+)?\s*/\s*5\b|\b\d{1,4}\s+avis\b", assistant_text or "", flags=re.I))
    locals_list = (_last_tool_payload or {}).get("local_results") or []
    if has_numbers and not locals_list:
        print("\n[CHECK] L'assistant cite des notes/avis mais SerpAPI n'a renvoyé aucun local pack. "
              "Ces chiffres peuvent être inventés.\n")

def main():
    # Rappel de la date courante en console
    print(f"Date/heure courante: {datetime.now().isoformat(timespec='seconds')}")
    messages = [{"role": "system", "content": SYSTEM_MSG}]
    print("REPL Jan v1-4B + SerpAPI + LangExtract — 'exit' pour quitter. (logs: console + jan_trace.jsonl)")
    while True:
        try:
            user = input("\n➤ Toi: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye."); break
        if user.lower() in {"exit", "quit"}:
            print("Bye."); break
        if not user:
            continue
        log("user.input", user=user)
        messages.append({"role": "user", "content": user})
        answer = chat_round(messages)
        messages.append({"role": "assistant", "content": answer})
        print("\n🤖 Assistant:\n" + answer)
        warn_if_numbers_without_locals(answer)
        print_sources_from_all_searches()

if __name__ == "__main__":
    main()