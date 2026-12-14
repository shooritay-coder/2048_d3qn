import customtkinter as ctk
import torch
import numpy as np
import torch.optim as optim
from replay_buffer import ReplayBuffer
from D3QN import D3QNModel
from Env import HybridGameObserver
from Env import Game2048Env
import os


def load_checkpoint(path):
    global epsilon

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        policy_net.load_state_dict(checkpoint["policy_net"])
        target_net.load_state_dict(checkpoint["target_net"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        # Replay buffer (fully restored)
        memory.load_state_dict(checkpoint["replay_buffer"])

        epsilon = checkpoint["epsilon"]
        start_episode = checkpoint["episode"]
        frame_idx = checkpoint.get("frame_idx", 0)

        print(f"✅ Loaded checkpoint from episode {start_episode}")
        return start_episode, frame_idx
    except FileNotFoundError:
        print("Error: Could not find the checkpoint file. Check the path!")
        return 0,0

def load_trained_agent(model_path):

    model = D3QNModel()

    try:
        # 2. Load the "learned weights" into the model
        # map_location ensures it loads even if you trained on GPU but are running on CPU
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

        # 3. Set to evaluation mode (turns off dropout/batchnorm)
        model.eval()
        print(f"Successfully loaded agent from {model_path}")
        return model
    except FileNotFoundError:
        print("Error: Could not find the weight file. Check the path!")
        return None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize your nets (assuming DQN class is defined)
policy_net = D3QNModel().to(device)
target_net = D3QNModel().to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=5e-5)
memory = ReplayBuffer(1200000, device)
epsilon = 1.0 # Will be overwritten by checkpoint
checkpoint_path = r"C:\Users\מחשב\PycharmProjects\2048 GUI\2048_checkpoint .pth"
start_ep, frames = load_checkpoint(checkpoint_path)
# 3. CRITICAL: Switch to eval mode so the AI doesn't make random moves
policy_net.eval()
if __name__ == "__main__":
    env = Game2048Env()

    print("Launching GUI... Click 'Enable AI' to watch it play!")
    app = HybridGameObserver(env, policy_net)
    app.mainloop()