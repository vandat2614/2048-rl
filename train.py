import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import deque

from game_2048 import Game2048Env
from agent import DQNAgent

# ---- Hyperparameters ----
NUM_EPISODES = 50000
SAVE_INTERVAL = 1000
LOG_INTERVAL = 100
PLOT_INTERVAL = 500
CHECKPOINT_DIR = "checkpoints"
PLOT_DIR = "plots"


def plot_training(scores, max_tiles, losses, episode):
    """Save training plots."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Score
    axes[0].plot(scores, alpha=0.3, color="blue")
    if len(scores) >= 100:
        avg = np.convolve(scores, np.ones(100) / 100, mode="valid")
        axes[0].plot(range(99, len(scores)), avg, color="red", linewidth=2)
    axes[0].set_title("Score")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Score")

    # Max tile
    axes[1].plot(max_tiles, alpha=0.3, color="green")
    if len(max_tiles) >= 100:
        avg = np.convolve(max_tiles, np.ones(100) / 100, mode="valid")
        axes[1].plot(range(99, len(max_tiles)), avg, color="red", linewidth=2)
    axes[1].set_title("Max Tile")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Max Tile")

    # Loss
    if losses:
        axes[2].plot(losses, alpha=0.3, color="orange")
        if len(losses) >= 100:
            avg = np.convolve(losses, np.ones(100) / 100, mode="valid")
            axes[2].plot(range(99, len(losses)), avg, color="red", linewidth=2)
    axes[2].set_title("Loss")
    axes[2].set_xlabel("Train Step")
    axes[2].set_ylabel("Loss")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"training_{episode}.png"), dpi=100)
    plt.close()


def train():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    env = Game2048Env()
    agent = DQNAgent()

    # Logging
    all_scores = []
    all_max_tiles = []
    all_losses = []
    recent_scores = deque(maxlen=LOG_INTERVAL)
    recent_max_tiles = deque(maxlen=LOG_INTERVAL)
    recent_steps = deque(maxlen=LOG_INTERVAL)
    recent_losses = deque(maxlen=LOG_INTERVAL)

    t0 = time.time()
    print(f"Training {NUM_EPISODES} games | Device: {agent.device}")
    print("-" * 60)

    for episode in range(1, NUM_EPISODES + 1):
        state = env.reset()
        episode_losses = []

        while not env.done:
            valid_actions = env.get_valid_actions()
            action = agent.select_action(state, valid_actions)
            next_state, reward, done = env.step(action)

            agent.store(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                episode_losses.append(loss)

            state = next_state

        # Logging
        score = env.score
        max_tile = env.max_tile()
        all_scores.append(score)
        all_max_tiles.append(max_tile)
        recent_scores.append(score)
        recent_max_tiles.append(max_tile)
        recent_steps.append(env.steps)
        if episode_losses:
            avg_ep_loss = np.mean(episode_losses)
            recent_losses.append(avg_ep_loss)
            all_losses.extend(episode_losses)

        if episode % LOG_INTERVAL == 0:
            elapsed = time.time() - t0
            avg_score = np.mean(recent_scores)
            max_max = max(recent_max_tiles)
            avg_steps = np.mean(recent_steps)
            avg_loss = np.mean(recent_losses) if recent_losses else 0.0
            print(
                f"{elapsed:>7.1f}s | "
                f"Game {episode:>5d} | "
                f"Avg Score: {avg_score:>7.1f} | "
                f"Max: {max_max:>5d} | "
                f"Avg Steps: {avg_steps:>7.1f} | "
                f"Loss: {avg_loss:>8.4f} | "
                f"Eps: {agent.epsilon:.3f}"
            )

        if episode % PLOT_INTERVAL == 0:
            plot_training(all_scores, all_max_tiles, all_losses, episode)

        if episode % SAVE_INTERVAL == 0:
            path = os.path.join(CHECKPOINT_DIR, f"dqn_{episode}.pt")
            agent.save(path)

    # Final save
    agent.save(os.path.join(CHECKPOINT_DIR, "dqn_final.pt"))
    plot_training(all_scores, all_max_tiles, all_losses, NUM_EPISODES)
    elapsed = time.time() - t0
    print("-" * 60)
    print(f"Training complete! Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    train()
