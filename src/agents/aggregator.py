from spade.agent import Agent
from spade.behaviour import FSMBehaviour, State
from spade.message import Message
from src.model import SimpleCNN
from src.utils import model_to_string, string_to_model, average_weights
import torch
import torch.nn.functional as F

# Définition des états de la FSM
STATE_DISTRIBUTE = "STATE_DISTRIBUTE"
STATE_RECEIVE    = "STATE_RECEIVE"
STATE_AGGREGATE  = "STATE_AGGREGATE"
STATE_EVALUATE   = "STATE_EVALUATE"
STATE_FINISH     = "STATE_FINISH"

class AggregatorAgent(Agent):
    def __init__(self, jid, password, test_loader, worker_jids, rounds=5):
        super().__init__(jid, password)
        self.test_loader = test_loader
        self.worker_jids = worker_jids
        self.rounds = rounds
        self.current_round = 0
        self.global_model = SimpleCNN()
        self.received_weights = [] # Stocke les réponses temporaires

    async def setup(self):
        fsm = self.FedAvgFSM()
        
        # Construction de la machine à états
        fsm.add_state(name=STATE_DISTRIBUTE, state=self.DistributeState(), initial=True)
        fsm.add_state(name=STATE_RECEIVE,    state=self.ReceiveState())
        fsm.add_state(name=STATE_AGGREGATE,  state=self.AggregateState())
        fsm.add_state(name=STATE_EVALUATE,   state=self.EvaluateState())
        fsm.add_state(name=STATE_FINISH,     state=self.FinishState())
        
        # Transitions
        fsm.add_transition(source=STATE_DISTRIBUTE, dest=STATE_RECEIVE)
        fsm.add_transition(source=STATE_RECEIVE,    dest=STATE_RECEIVE)   # Boucle tant qu'on n'a pas tout reçu
        fsm.add_transition(source=STATE_RECEIVE,    dest=STATE_AGGREGATE) # Tout reçu -> Agrégation
        fsm.add_transition(source=STATE_AGGREGATE,  dest=STATE_EVALUATE)
        fsm.add_transition(source=STATE_EVALUATE,   dest=STATE_DISTRIBUTE)# Round suivant
        fsm.add_transition(source=STATE_EVALUATE,   dest=STATE_FINISH)    # Fini
        
        self.add_behaviour(fsm)

    # --- CLASSES INTERNES POUR LES ÉTATS ---
    
    class FedAvgFSM(FSMBehaviour):
        pass

    class DistributeState(State):
        async def run(self):
            self.agent.current_round += 1
            print(f"\n--- ROUND {self.agent.current_round}/{self.agent.rounds} ---")
            print("[Aggregator] Distribution du modèle global aux workers...")
            
            # Conversion du modèle actuel en string
            model_str = model_to_string(self.agent.global_model.state_dict())
            
            # Envoi à tous les workers
            for worker in self.agent.worker_jids:
                msg = Message(to=worker)
                msg.set_metadata("performative", "request")
                msg.body = model_str
                await self.send(msg)
            
            self.agent.received_weights = [] # Reset du buffer de réception
            self.set_next_state(STATE_RECEIVE)

    class ReceiveState(State):
        async def run(self):
            # Attend une réponse
            msg = await self.receive(timeout=60)
            
            if msg:
                print(f"[Aggregator] Réponse reçue de {msg.sender}")
                w_local = string_to_model(msg.body)
                self.agent.received_weights.append(w_local)
            
            # Vérifie si on a reçu les réponses de tous les workers
            if len(self.agent.received_weights) >= len(self.agent.worker_jids):
                self.set_next_state(STATE_AGGREGATE)
            else:
                # On continue d'attendre
                self.set_next_state(STATE_RECEIVE)

    class AggregateState(State):
        async def run(self):
            print("[Aggregator] Agrégation des poids (FedAvg)...")
            
            # Utilisation de la fonction utilitaire codée en Phase 3
            avg_weights = average_weights(self.agent.received_weights)
            
            # Mise à jour du modèle global
            self.agent.global_model.load_state_dict(avg_weights)
            self.set_next_state(STATE_EVALUATE)

    class EvaluateState(State):
        async def run(self):
            self.agent.global_model.eval()
            test_loss = 0
            correct = 0
            
            # Test standard PyTorch sur les données de test (jamais vues par les workers)
            with torch.no_grad():
                for data, target in self.agent.test_loader:
                    output = self.agent.global_model(data)
                    test_loss += F.nll_loss(output, target, reduction='sum').item()
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += pred.eq(target.view_as(pred)).sum().item()

            test_loss /= len(self.agent.test_loader.dataset)
            accuracy = 100. * correct / len(self.agent.test_loader.dataset)
            
            print(f"[Aggregator] Résultat Round {self.agent.current_round}: Accuracy = {accuracy:.2f}%")
            
            if self.agent.current_round >= self.agent.rounds:
                self.set_next_state(STATE_FINISH)
            else:
                self.set_next_state(STATE_DISTRIBUTE)

    class FinishState(State):
        async def run(self):
            print("[Aggregator] Apprentissage terminé. Arrêt du système.")
            await self.agent.stop()