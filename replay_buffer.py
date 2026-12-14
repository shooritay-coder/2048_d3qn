import customtkinter as ctk
import torch
import numpy as np
class ReplayBuffer:
    def __init__(self, capacity, device, alpha=0.5):
        self.capacity = capacity
        self.device = device
        self.alpha = alpha

        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0
    def push(self, state, action, reward, next_state, done, next_valid_moves):

        # Create valid mask
        valid_mask = np.zeros(4, dtype=np.float32)
        valid_mask[next_valid_moves] = 1.0

        data = (
            state.copy(),        # numpy array (4x4)
            action,              # int
            reward,              # float
            next_state.copy(),   # numpy array
            done,                # bool
            valid_mask           # numpy array
        )

        max_priority = self.priorities.max() if self.buffer else 1.0

        if len(self.buffer) < self.capacity:
            self.buffer.append(data)
        else:
            self.buffer[self.pos] = data

        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):

        if len(self.buffer) == self.capacity:
            priorities = self.priorities
        else:
            priorities = self.priorities[:self.pos]

        probs = priorities ** self.alpha
        probs_sum = probs.sum()

        if probs_sum == 0:
            probs = np.ones_like(probs) / len(probs)
        else:
            probs /= probs_sum

        indices = np.random.choice(len(self.buffer), batch_size, p=probs)

        samples = [self.buffer[i] for i in indices]

        states, actions, rewards, next_states, dones, valid_masks = zip(*samples)

        # Convert to tensors here (fast)
        states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(self.device)

        actions = torch.tensor(actions, dtype=torch.long).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        valid_masks = torch.as_tensor(np.array(valid_masks), dtype=torch.bool)

        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()

        weights = torch.tensor(weights, dtype=torch.float32).to(self.device)

        return (
            states,
            actions,
            rewards,
            next_states,
            dones,
            valid_masks,
            indices,
            weights
        )

    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-5

    def __len__(self):
        return len(self.buffer)

    def state_dict(self):
      return {
          "buffer": self.buffer,
          "priorities": self.priorities,
          "pos": self.pos,
          "capacity": self.capacity
      }

    def load_state_dict(self, state_dict):
      self.buffer = state_dict["buffer"]
      self.priorities = state_dict["priorities"]
      self.pos = state_dict["pos"]
      self.capacity = state_dict["capacity"]