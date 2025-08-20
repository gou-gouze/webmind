# Perplexity Clone

Un clone de Perplexity utilisant Python, Ollama et SerpAPI pour fournir des réponses enrichies par des recherches web en temps réel.

## Description

Ce projet est un assistant conversationnel qui :
- Utilise **Ollama** avec le modèle Jan-v1-4B pour les conversations
- Intègre **SerpAPI** pour effectuer des recherches Google en temps réel
- Utilise **LangExtract** pour optimiser les requêtes de recherche
- Trace toutes les interactions dans un fichier JSONL
- Fournit des réponses factuelles avec sources

## Prérequis

### 1. Ollama
Installer Ollama et télécharger les modèles nécessaires :
```bash
# Installation d'Ollama (selon votre OS)
curl -fsSL https://ollama.com/install.sh | sh

# Téléchargement des modèles
ollama pull llama3.2
ollama pull hf.co/janhq/Jan-v1-4B-GGUF:latest
```

### 2. Clé API SerpAPI
1. Créer un compte sur [SerpAPI](https://serpapi.com/)
2. Récupérer votre clé API
3. Créer un fichier `.env` à la racine du projet :
```bash
SERPAPI_API_KEY=votre_cle_api_ici
```

### 3. Dépendances Python
```bash
pip install -r requirements.txt
```

Si le fichier `requirements.txt` n'existe pas, installer manuellement :
```bash
pip install requests ollama python-dotenv langextract
```

## Utilisation

### Lancement du programme
```bash
python jan_serpapi_repl.py
```

### Commandes disponibles
- Tapez votre question en français
- Le système effectuera automatiquement des recherches si nécessaire
- Tapez `exit` ou `quit` pour quitter
- Utilisez `Ctrl+C` pour arrêter

### Exemples de questions
```
➤ Toi: Qui est le président français actuel ?
➤ Toi: Meilleurs restaurants à Lyon
➤ Toi: Comment réparer un écran cassé ?
➤ Toi: Netflix vs Disney Plus comparaison
```

## Configuration

### Variables d'environnement
- `SERPAPI_API_KEY` : Clé API SerpAPI (obligatoire)
- `DEBUG` : Active les logs détaillés (défaut: True)
- `FORCE_SEARCH` : Force la recherche sur certains mots-clés (défaut: True)

### Paramètres modifiables
Dans le fichier `jan_serpapi_repl.py` :
- `LANGEXTRACT_MODEL` : Modèle pour la génération de requêtes
- `CHAT_MODEL` : Modèle principal pour les conversations
- `TRIGGER_WORDS` : Mots déclenchant une recherche forcée

## Fonctionnalités

### Recherche intelligente
- Détection automatique du besoin de recherche
- Génération de requêtes optimisées via LangExtract
- Recherches multiples pour enrichir les réponses
- Support des résultats locaux (entreprises, avis)

### Traçabilité
- Toutes les interactions sont sauvegardées dans `jan_trace.jsonl`
- Logs détaillés des requêtes et réponses
- Affichage des sources utilisées

### Sécurité
- Validation des requêtes générées
- Nettoyage des données avant traitement
- Gestion d'erreurs robuste

## Fichiers du projet

- `jan_serpapi_repl.py` : Script principal
- `jan_trace.jsonl` : Fichier de logs (généré automatiquement)
- `.env` : Variables d'environnement (à créer)
- `README.md` : Ce guide d'utilisation

## Troubleshooting

### Problèmes courants

**Erreur "SERPAPI_API_KEY not found"**
```bash
# Vérifier que le fichier .env existe et contient :
SERPAPI_API_KEY=votre_cle_api
```

**Erreur de connexion Ollama**
```bash
# Vérifier qu'Ollama est lancé
ollama serve
```

**Modèles manquants**
```bash
ollama pull llama3.2
ollama pull hf.co/janhq/Jan-v1-4B-GGUF:latest
```

**Dépendances manquantes**
```bash
pip install requests ollama python-dotenv
# LangExtract est optionnel
pip install langextract
```

## License

Projet personnel - usage libre

## Contribution

Pour contribuer :
1. Fork le projet
2. Créer une branche feature
3. Commit vos changements
4. Pousser vers la branche
5. Ouvrir une Pull Request