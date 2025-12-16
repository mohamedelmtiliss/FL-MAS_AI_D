### 1\. Démarrer l'infrastructure (Docker XMPP)

Assurez-vous d'être à la racine du dossier où se trouve votre fichier `docker-compose.yml`.

```bash
# 1. Lancer le serveur XMPP en arrière-plan
docker-compose up -d

# (Attendre 5-10 secondes que le serveur s'initialise)

# 2. Créer le compte de l'Agrégateur
docker exec -it xmpp_server bin/ejabberdctl register aggregator localhost password

# 3. Créer les comptes des 3 Workers
docker exec -it xmpp_server bin/ejabberdctl register worker1 localhost password
docker exec -it xmpp_server bin/ejabberdctl register worker2 localhost password
docker exec -it xmpp_server bin/ejabberdctl register worker3 localhost password
```

### 2\. Installer les dépendances Python

Si ce n'est pas déjà fait dans votre environnement virtuel :

```bash
pip install spade torch torchvision numpy aiosasl
```

### 3\. Vérifications (Optionnel)

Pour s'assurer que les données et le modèle fonctionnent avant de lancer la simulation complète.

```bash
# Vérifier la distribution des données (IID vs Non-IID)
python test_distribution.py

# Vérifier que la sérialisation/compression du modèle fonctionne
python test_serialization.py
```

### 4\. Lancer la Simulation (Entraînement)

C'est la commande principale. Assurez-vous d'avoir sauvegardé vos fichiers (`src/main.py`, `src/utils.py`, `src/agents/worker.py`).

```bash
python -m src.main
```

*Pour arrêter la simulation : faites `CTRL+C` dans le terminal.*

### 5\. Nettoyage (À la fin du projet)

Pour éteindre le serveur XMPP et libérer les ressources.

```bash
docker-compose down
```