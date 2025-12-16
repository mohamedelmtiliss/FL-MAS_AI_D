import asyncio
from spade.agent import Agent
from spade.behaviour import OneShotBehaviour

class DummyAgent(Agent):
    class InformBehav(OneShotBehaviour):
        async def run(self):
            print(f"✅ {self.agent.name} est connecté et actif !")
            # Pas besoin d'arrêter l'agent ici, on le fera dans le main
            
    async def setup(self):
        print(f"Tentative de connexion pour {self.jid}...")
        b = self.InformBehav()
        self.add_behaviour(b)

async def main():
    # Configuration de l'agent
    agent = DummyAgent("aggregator@localhost", "password")
    
    # Démarrage asynchrone (LE CORRECTION EST ICI)
    await agent.start()
    print("Agent démarré, attente du comportement...")

    # On attend quelques secondes pour laisser le temps au message de s'afficher
    # car l'agent tourne en tâche de fond
    try:
        while agent.is_alive():
            await asyncio.sleep(1)
            # Pour le test, on peut couper après 3 secondes si le message est apparu
            if agent.behaviours: # Juste pour vérifier qu'il a chargé
                 # Dans un vrai cas, on attendrait un signal de fin
                 await asyncio.sleep(1) 
                 break
    except KeyboardInterrupt:
        pass
    
    # Arrêt propre
    await agent.stop()
    print("Agent arrêté.")

if __name__ == "__main__":
    # Point d'entrée pour exécuter du code asynchrone
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Interrompu par l'utilisateur")