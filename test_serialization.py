import torch
from src.model import SimpleCNN
from src.utils import model_to_string, string_to_model

# 1. Initialiser un modèle aléatoire
original_model = SimpleCNN()
original_weights = original_model.state_dict()

print("1. Modèle créé.")
print(f"   Poids de la première couche (extrait) : {original_weights['conv1.weight'][0][0]}")

# 2. Conversion en string (Simulation de l'envoi XMPP)
message_payload = model_to_string(original_weights)
print(f"2. Modèle converti en texte. Taille du message : {len(message_payload)} caractères.")

# 3. Reconstruction (Simulation de la réception)
reconstructed_weights = string_to_model(message_payload)
new_model = SimpleCNN()
new_model.load_state_dict(reconstructed_weights)

print("3. Modèle reconstruit.")
print(f"   Poids de la première couche (extrait) : {new_model.state_dict()['conv1.weight'][0][0]}")

# 4. Vérification mathématique
is_same = True
for key in original_weights:
    if not torch.equal(original_weights[key], new_model.state_dict()[key]):
        is_same = False
        break

if is_same:
    print("\n✅ SUCCÈS : Le modèle a survécu à la sérialisation !")
else:
    print("\n❌ ÉCHEC : Les poids ont été altérés.")