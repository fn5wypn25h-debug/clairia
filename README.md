# CLAIR — prototype de modèle indépendant

Ce dépôt contient un **prototype pédagogique** d'un petit Transformer autorégressif entraîné à partir de zéro.

## Important
- Ce prototype n'est pas un assistant conversationnel performant.
- Le corpus `data/training.txt` est minuscule : il sert uniquement à tester le pipeline.
- Un vrai modèle nécessite beaucoup plus de données, de calcul, de tests et un entraînement adapté.
- Le modèle n'utilise pas l'API de ChatGPT ou de Claude.
- Ne publiez jamais de clés API, mots de passe ou données personnelles dans ce dépôt.

## Entraînement
```bash
pip install -r requirements.txt
python train.py
```

Le script produit `clair_checkpoint.pt`.

## Lancer l'API
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

L'API expose `GET /health` et `POST /chat`.

## Render
Pour un premier test CPU, configurez :
- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`

Le modèle entraîné doit être disponible dans le service sous `clair_checkpoint.pt`.
Sans ce fichier, l'API répond explicitement qu'aucun modèle entraîné n'est installé.
