import os
import torch
from D3QN import D3QNModel
from Env import HybridGameObserver, Game2048Env

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "2048_d3qn_weights.pt")


def load_trained_agent(model_path):
    model = D3QNModel()
    # map_location lets weights trained on a GPU run on a CPU
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    return model


if __name__ == "__main__":
    agent = load_trained_agent(WEIGHTS_PATH)
    env = Game2048Env()

    print("Launching GUI... Click 'Enable AI' to watch it play!")
    app = HybridGameObserver(env, agent)
    app.mainloop()
