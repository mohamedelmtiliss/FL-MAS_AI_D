import time
import copy # <--- Nouveau
import torch
import torch.optim as optim
import torch.nn.functional as F
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.message import Message
from src.model import SimpleCNN
from src.utils import string_to_model, model_to_string

class WorkerAgent(Agent):
    def __init__(self, jid, password, train_loader, epochs=1, mu=0.01):
        super().__init__(jid, password)
        self.train_loader = train_loader
        self.epochs = epochs
        self.mu = mu  # Paramètre FedProx (0.0 = FedAvg standard)
        self.model = SimpleCNN()
        
    class TrainBehaviour(CyclicBehaviour):
        async def run(self):
            print(f"[{self.agent.name}] En attente de modèle...")
            msg = await self.receive(timeout=100) # Timeout augmenté
            
            if msg:
                print(f"[{self.agent.name}] Modèle reçu !")
                
                # 1. Chargement du modèle global
                global_weights = string_to_model(msg.body)
                self.agent.model.load_state_dict(global_weights)
                
                # 2. Sauvegarde d'une COPIE IMMUABLE pour FedProx
                # On a besoin de comparer le modèle qui change (self.agent.model)
                # avec le modèle original reçu (global_model)
                global_model = copy.deepcopy(self.agent.model)
                global_model.eval()
                
                # 3. Entraînement
                optimizer = optim.SGD(self.agent.model.parameters(), lr=0.01, momentum=0.5)
                self.agent.model.train()
                
                for epoch in range(self.agent.epochs):
                    for batch_idx, (data, target) in enumerate(self.agent.train_loader):
                        optimizer.zero_grad()
                        output = self.agent.model(data)
                        
                        # --- CŒUR DE FEDPROX ---
                        # Perte standard (classification)
                        loss = F.nll_loss(output, target)
                        
                        # Terme Proximal : ||w - w_t||^2
                        # On punit si les poids locaux s'éloignent trop des poids globaux
                        if self.agent.mu > 0:
                            proximal_term = 0.0
                            for w, w_t in zip(self.agent.model.parameters(), global_model.parameters()):
                                proximal_term += (w - w_t).norm(2)
                            
                            loss += (self.agent.mu / 2.0) * proximal_term
                        # -----------------------

                        loss.backward()
                        optimizer.step()
                
                print(f"[{self.agent.name}] Entraînement terminé (FedProx mu={self.agent.mu}).")

                # 4. Renvoi
                new_weights_str = model_to_string(self.agent.model.state_dict())
                reply = msg.make_reply()
                reply.body = new_weights_str
                await self.send(reply)

    async def setup(self):
        b = self.TrainBehaviour()
        self.add_behaviour(b)