import customtkinter as ctk
import torch
import numpy as np
import random

COLORS = {
    0: ("#cdc1b4", "#776e65"),    # Empty
    2: ("#eee4da", "#776e65"),    # log2 = 1
    4: ("#ede0c8", "#776e65"),    # log2 = 2
    8: ("#f2b179", "#f9f6f2"),    # log2 = 3
    16: ("#f59563", "#f9f6f2"),   # log2 = 4
    32: ("#f67c5f", "#f9f6f2"),   # log2 = 5
    64: ("#f65e3b", "#f9f6f2"),   # log2 = 6
    128: ("#edcf72", "#f9f6f2"),  # log2 = 7
    256: ("#edcc61", "#f9f6f2"),  # log2 = 8
    512: ("#edc850", "#f9f6f2"),  # log2 = 9
    1024: ("#edc53f", "#f9f6f2"), # log2 = 10
    2048: ("#edc22e", "#f9f6f2"), # log2 = 11
}

def preprocess_board(board):
    """
    Converts a 4x4 log2 board into a (1, 16, 4, 4) tensor for the CNN.
    """
    # Create an empty 16-channel representation
    one_hot = np.zeros((16, 4, 4), dtype=np.float32)

    for i in range(16):
        # Mark '1' where the board value matches the power of 2 (index i)
        one_hot[i][board == i] = 1.0

    # Add the 'batch' dimension: (1, 16, 4, 4)
    return torch.from_numpy(one_hot).unsqueeze(0)

class HybridGameObserver(ctk.CTk):
    def __init__(self, env, agent):
        super().__init__()
        self.env = env
        self.agent = agent
        self.ai_running = False

        self.title("2048: Human vs AI")
        self.geometry("500x700")

        # UI Setup
        self.stats_label = ctk.CTkLabel(self, text="Mode: Human | Max Tile: 0", font=("Helvetica", 18))
        self.stats_label.pack(pady=10)

        # Board Rendering (Reuse your previous grid setup here)
        self.setup_board()

        # Toggle AI Button
        self.ai_toggle_btn = ctk.CTkButton(self, text="Enable AI Autoplay", command=self.toggle_ai, fg_color="green")
        self.ai_toggle_btn.pack(pady=10)

        # Reset Button
        self.reset_btn = ctk.CTkButton(self,text="Reset Game",command=self.reset_game,fg_color="#776e65",hover_color="#5a524c")
        self.reset_btn.pack(pady=10)

        # Bind Keyboard for Manual Play
        self.bind("<Up>", lambda e: self.manual_step(0))
        self.bind("<Down>", lambda e: self.manual_step(1))
        self.bind("<Left>", lambda e: self.manual_step(2))
        self.bind("<Right>", lambda e: self.manual_step(3))
        # Support WASD too
        self.bind("w", lambda e: self.manual_step(0))
        self.bind("s", lambda e: self.manual_step(1))
        self.bind("a", lambda e: self.manual_step(2))
        self.bind("d", lambda e: self.manual_step(3))

        self.update_board_visuals()

    def toggle_ai(self):
        self.ai_running = not self.ai_running
        if self.ai_running:
            self.ai_toggle_btn.configure(text="Disable AI (Manual Mode)", fg_color="red")
            self.run_ai_loop()
        else:
            self.ai_toggle_btn.configure(text="Enable AI Autoplay", fg_color="green")

    def reset_game(self):
        # 1. Stop AI if it's currently moving
        self.ai_running = False
        self.ai_toggle_btn.configure(text="Enable AI Autoplay", fg_color="green")

        # 2. Reset the Environment
        self.env.reset()

        # 3. Clear labels and UI status
        self.stats_label.configure(text="Manual Mode | Max Tile: 0", text_color="white")
        self.update_board_visuals()

        # 4. Update the Title
        self.title("2048 - New Game Started")
        print("Game Reset: Board cleared.")

    def run_ai_loop(self):
        if self.ai_running:
            # 1. Process the board for the CNN
            state_tensor = preprocess_board(self.env.board)

            # Move to GPU if your model is on GPU
            # state_tensor = state_tensor.to('cuda')

            with torch.no_grad():
                # 2. Get the model's prediction
                q_values = self.agent(state_tensor)

                # 3. Mask invalid moves so the AI doesn't get stuck
                valid_moves = self.env.valid_moves_from_board(self.env.board)

                if not valid_moves:
                    self.ai_running = False
                    return

                # Create a mask of -infinity for invalid moves
                mask = torch.full((4,), float('-inf'))
                for move in valid_moves:
                    mask[move] = 0

                # Pick the best valid move
                action = (q_values.cpu() + mask).argmax().item()

            # 4. Execute move
            _, reward, done, _ = self.env.step(action)
            self.update_board_visuals(reward)

            if not done:
                # Set the speed (e.g., 100ms per move)
                self.after(200, self.run_ai_loop)
            else:
                self.ai_running = False
                self.stats_label.configure(text="GAME OVER", text_color="red")

    def manual_step(self, action):
        if not self.ai_running:  # Only allow keys if AI is off
            _, reward, done, _ = self.env.step(action)
            self.update_board_visuals(reward)
            if done:
                self.stats_label.configure(text="GAME OVER", text_color="red")

    def update_board_visuals(self, reward=0.0):
        # 1. Calculate current game stats
        current_board = self.env.board
        max_log = np.max(current_board)
        max_t = 2 ** int(max_log) if max_log > 0 else 0

        # 2. Update the Window Title
        # This will change the text at the very top of the window frame
        mode_text = "AI" if self.ai_running else "Manual"
        self.title(f"2048 - Mode: {mode_text} | Max Tile: {max_t}")

        # 3. Update the labels and stats (your existing logic)
        for r in range(4):
            for c in range(4):
                log_val = int(current_board[r][c])
                actual_val = 2 ** log_val if log_val > 0 else 0
                bg_color, text_color = COLORS.get(actual_val, ("#3c3a32", "#f9f6f2"))
                self.cells[r][c].configure(
                    text=str(actual_val) if actual_val > 0 else "",
                    fg_color=bg_color,
                    text_color=text_color
                )

        self.stats_label.configure(text=f"Max Tile: {max_t} | Reward: {reward:.2f}")

    def setup_board(self):
        """This is the missing function! It builds the 4x4 grid."""
        self.board_frame = ctk.CTkFrame(self, fg_color="#bbada0")
        self.board_frame.pack(padx=20, pady=20)

        self.cells = []
        for r in range(4):
            row_cells = []
            for c in range(4):
                cell = ctk.CTkLabel(
                    self.board_frame, text="", width=90, height=90,
                    corner_radius=5, font=("Helvetica", 32, "bold"), fg_color="#cdc1b4"
                )
                cell.grid(row=r, column=c, padx=5, pady=5)
                row_cells.append(cell)
            self.cells.append(row_cells)
class Game2048Env:
    def __init__(self):
        self.size = 4
        self.reset()

    def reset(self):
        self.board = np.zeros((4, 4), dtype=int)
        self._add_random_tile()
        self._add_random_tile()
        self.prev_max_tile = 0
        self.prev_action = None
        return self.board.copy()

    def step(self, action):
        old_board = self.board.copy()
        reward, moved = self._move(action)
        if moved:
          self._add_random_tile()
        else:
          reward -= 1

        done = not self._can_move()
        return self.board.copy(), reward, done, {}

    def _add_random_tile(self):
        empty = list(zip(*np.where(self.board == 0)))
        if empty:
            r, c = random.choice(empty)
            self.board[r, c] = 1 if random.random() < 0.9 else 2

    def _move(self, action):
      reward = 0
      moved = False
      #Apply move and get merge reward
      for i in range(4):
          if action == 0:  # UP
              line = self.board[:, i]
          elif action == 1:  # DOWN
              line = self.board[::-1, i]
          elif action == 2:  # LEFT
              line = self.board[i, :]
          else:  # RIGHT
              line = self.board[i, ::-1]

          merged, score = self._merge(line)
          reward += score
          if not np.array_equal(line, merged):
            moved = True
          # Update board
          if action == 0:
              self.board[:, i] = merged
          elif action == 1:
              self.board[::-1, i] = merged
          elif action == 2:
              self.board[i, :] = merged
          else:
              self.board[i, ::-1] = merged

      empty = np.sum(self.board == 0)
      smooth = 0
      for i in range(4):
        for j in range(4):
          if self.board[i][j] != 0:
            val = self.board[i][j]
            for dx, dy in [(1,0),(0,1)]:
              ni, nj = i+dx, j+dy
              if 0 <= ni < 4 and 0 <= nj < 4 and self.board[ni][nj] != 0:
                smooth -= abs(val - self.board[ni][nj])
      mono = 0
      for r in range(4):
        row = self.board[r]
        # We use (-1)**r so that:
        # Row 0: multiplier = 1  (wants row[i] > row[i+1])
        # Row 1: multiplier = -1 (wants row[i+1] > row[i])
        multiplier = (-1)**r
        for i in range(3):
            # This adds points if the order follows the snake and
            # subtracts them if it breaks the snake
            mono += multiplier * (row[i] - row[i+1])

    # Column Monotonicity (The Downward Flow)
      for col in self.board.T:
          for i in range(3):
              # Generally, we want larger tiles higher up (UP/LEFT strategy)
              mono += (col[i] - col[i+1])
          sorted_tiles = np.sort(self.board.flatten())
      max_tile = sorted_tiles[-1]
      second_tile = sorted_tiles[-2]
      progress = (max_tile - self.prev_max_tile)*0.5*max_tile

      reward += 0.1 * empty + 0.15 * mono + 0.15 * smooth + 1.0 * progress

      # Corner bonus
      weights = np.array([
        [200, 100, 80, 60],
        [ 10,  20, 30, 40],
        [  9,   8,  7,  6],
        [  1,   2,  3,  4]
    ])
    # Using your 0.001 multiplier to prevent domination
      reward += np.sum(self.board * weights) * 0.001
      if (max_tile == self.board[0,0]):
        reward += 2
      reward = reward / 10
      return reward, moved
    def _merge(self, line):
        non_zero = line[line != 0]
        merged = []
        reward = 0
        skip = False

        for i in range(len(non_zero)):
            if skip:
                skip = False
                continue
            if i + 1 < len(non_zero) and non_zero[i] == non_zero[i + 1]:
                value = non_zero[i] + 1
                merged.append(value)
                reward += value
                skip = True
            else:
                merged.append(non_zero[i])

        merged += [0] * (4 - len(merged))
        return np.array(merged), reward

    def _can_move(self):
        if np.any(self.board == 0):
            return True
        for i in range(4):
            for j in range(4):
                if i < 3 and self.board[i][j] == self.board[i + 1][j]:
                    return True
                if j < 3 and self.board[i][j] == self.board[i][j + 1]:
                    return True
        return False

    def valid_moves_from_board(self, board):
      valid = []
      original_board = self.board.copy()
      original_prev_max = self.prev_max_tile

      for action in range(4):
          self.board = board.copy()
          self.prev_max_tile = original_prev_max
          _, moved = self._move(action)
          if moved:
              valid.append(action)

      self.board = original_board
      self.prev_max_tile = original_prev_max
      return valid
    def render(self):
        display_board = np.zeros_like(self.board, dtype=int)
        non_zero_indices = self.board != 0
        display_board[non_zero_indices] = np.exp2(self.board[non_zero_indices]).astype(int)
        print(display_board)
    def get_display_board(self):
        """Returns a 4x4 array with actual tile values (2, 4, 8...)"""
        display_board = np.zeros_like(self.board, dtype=np.int64)
        # Find where tiles are not zero
        mask = self.board > 0
        # Convert log2 values (1, 2, 3...) back to (2, 4, 8...)
        display_board[mask] = 2 ** self.board[mask].astype(int)
        return display_board
