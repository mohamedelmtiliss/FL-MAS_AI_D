import time
import sys
import asyncio
import spade
from src.data_loader import MNISTPartition
from src.agents.aggregator import AggregatorAgent
from src.agents.worker import WorkerAgent

# --- CONFIGURATION ---
SCENARIO = "IID"       # Choix : "IID" ou "NON-IID"
ROUNDS = 5             # Nombre de cycles d'agrégation
LOCAL_EPOCHS = 2       # Nombre d'époques d'entraînement local par worker
NUM_WORKERS = 3

# Identifiants XMPP
AGG_JID = "aggregator@localhost"
PASS = "password"
WORKER_JIDS = [f"worker{i+1}@localhost" for i in range(NUM_WORKERS)]

async def main():
    print(f"🚀 Démarrage de la simulation Federated Learning - Scénario : {SCENARIO}")
    
    # 1. Chargement et Partitionnement des Données
    print("--- Préparation des données ---")
    data_handler = MNISTPartition(num_workers=NUM_WORKERS)
    
    # Données pour l'agrégateur (Test global)
    test_loader = data_handler.get_test_loader()
    
    # Données pour les workers (Entraînement partitionné)
    worker_loaders = data_handler.get_worker_loaders(scenario=SCENARIO)
    print("✅ Données prêtes.")

    # 2. Création et Lancement des Workers
    workers = []
    print("\n--- Lancement des Workers ---")
    for i in range(NUM_WORKERS):
        jid = WORKER_JIDS[i]
        print(f"Initialisation de {jid}...")
        # w_agent = WorkerAgent(jid, PASS, worker_loaders[i], epochs=LOCAL_EPOCHS)
        w_agent = WorkerAgent(jid, PASS, worker_loaders[i], epochs=LOCAL_EPOCHS, mu=0.1)  # FedProx avec mu=0.1
        
        # NOTE : On utilise 'await' ici pour être sûr que l'agent est connecté
        await w_agent.start()
        workers.append(w_agent)
    
    print("Workers connectés et en attente.")

    # 3. Création et Lancement de l'Agrégateur
    print("\n--- Lancement de l'Agrégateur ---")
    agg_agent = AggregatorAgent(AGG_JID, PASS, test_loader, WORKER_JIDS, rounds=ROUNDS)
    await agg_agent.start()

    # 4. Boucle de surveillance
    print("\n--- Simulation en cours (CTRL+C pour arrêter) ---")
    try:
        while agg_agent.is_alive():
            # IMPORTANT : Utilisez asyncio.sleep et non time.sleep
            # time.sleep bloque tout le programme, y compris les agents.
            # asyncio.sleep rend la main aux agents pour qu'ils travaillent.
            await asyncio.sleep(1)
            
    except KeyboardInterrupt:
        print("\nInterruption utilisateur...")
    
    # 5. Nettoyage et Arrêt
    print("\n--- Fin de la simulation ---")
    await agg_agent.stop()
    for w in workers:
        await w.stop()
    print("Tous les agents sont arrêtés. Bye!")

if __name__ == "__main__":
    # spade.run lance la boucle d'événements asynchrone
    spade.run(main())