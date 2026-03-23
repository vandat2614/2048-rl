import numpy as np
import pygame
import random

from constants import *


class Game2048Env:
    """2048 game environment with Pygame rendering."""

    def __init__(self, size=4, fps=30):
        """
        Args:
            size: board dimension (size x size)
            fps: rendering speed (frames per second)
        """
        self.size = size
        self.fps = fps

        # Pygame
        self.screen = None
        self.clock = None
        self.font = None

        self.reset()

    def reset(self):
        """Reset game and return initial state."""
        self.board = np.zeros((self.size, self.size), dtype=np.int32)
        self.score = 0
        self.steps = 0
        self.done = False
        self._add_random_tile()
        self._add_random_tile()
        return self._get_state()

    def _add_random_tile(self):
        """Place a 2 (90%) or 4 (10%) on a random empty cell."""
        empty = list(zip(*np.where(self.board == 0)))
        if empty:
            r, c = random.choice(empty)
            self.board[r, c] = 4 if random.random() < 0.1 else 2

    def _slide_and_merge(self, row):
        """Slide non-zero tiles to the left and merge equal adjacent tiles."""
        tiles = row[row != 0]
        if len(tiles) == 0:
            return np.zeros(self.size, dtype=np.int32), 0

        merged = []
        score = 0
        i = 0
        while i < len(tiles):
            if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
                val = tiles[i] * 2
                merged.append(val)
                score += val
                i += 2
            else:
                merged.append(tiles[i])
                i += 1

        result = np.zeros(self.size, dtype=np.int32)
        result[:len(merged)] = merged
        return result, score

    def _apply_action(self, board, action):
        """Apply action on a board copy. Returns (new_board, reward)."""
        rotations = {UP: 1, RIGHT: 2, DOWN: 3, LEFT: 0}
        rotated = np.rot90(board, rotations[action]).copy()
        reward = 0
        for i in range(self.size):
            rotated[i], row_score = self._slide_and_merge(rotated[i])
            reward += row_score
        new_board = np.rot90(rotated, -rotations[action]).copy()
        return new_board, reward

    def step(self, action):
        """
        Execute one step.

        Args:
            action: UP, RIGHT, DOWN, or LEFT

        Returns:
            (state, reward, done)
        """
        if self.done:
            return self._get_state(), 0, True

        self.steps += 1
        old_board = self.board.copy()

        self.board, reward = self._apply_action(self.board, action)

        valid = not np.array_equal(old_board, self.board)
        if valid:
            self.score += reward
            self._add_random_tile()

        self.done = not self._has_valid_moves()

        return self._get_state(), reward, self.done

    def _has_valid_moves(self):
        """Check if any move can change the board."""
        if np.any(self.board == 0):
            return True
        for i in range(self.size):
            for j in range(self.size):
                val = self.board[i, j]
                if j + 1 < self.size and val == self.board[i, j + 1]:
                    return True
                if i + 1 < self.size and val == self.board[i + 1, j]:
                    return True
        return False

    def get_valid_actions(self):
        """Return list of actions that actually change the board."""
        valid = []
        for action in range(4):
            new_board, _ = self._apply_action(self.board, action)
            if not np.array_equal(self.board, new_board):
                valid.append(action)
        return valid

    def max_tile(self):
        return int(np.max(self.board))

    def _get_state(self):
        """
        Return multi-channel board representation.
        Each channel is a binary mask for a tile value (2, 4, 8, ..., 2^NUM_CHANNELS).
        Shape: (NUM_CHANNELS, size, size)
        """
        state = np.zeros((NUM_CHANNELS, self.size, self.size), dtype=np.float32)
        for i in range(NUM_CHANNELS):
            state[i] = (self.board == (2 ** (i + 1))).astype(np.float32)
        return state

    # ---- Rendering ----

    def render(self):
        """Render game to Pygame window."""
        if self.screen is None:
            pygame.init()
            screen_w = PADDING + BOARD_SIZE + PADDING + SIDEBAR_WIDTH + PADDING
            screen_h = PADDING + BOARD_SIZE + PADDING
            self.screen = pygame.display.set_mode((screen_w, screen_h))
            pygame.display.set_caption("2048 RL")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("consolas", 18)
            self.font_large = pygame.font.SysFont("consolas", 28, bold=True)
            self.font_tile = pygame.font.SysFont("arial", 42, bold=True)
            self.font_tile_small = pygame.font.SysFont("arial", 30, bold=True)

        board_x = PADDING
        board_y = PADDING

        # Background
        self.screen.fill(BG_COLOR)

        # Board background
        board_rect = pygame.Rect(board_x, board_y, BOARD_SIZE, BOARD_SIZE)
        pygame.draw.rect(self.screen, BOARD_COLOR, board_rect, border_radius=8)

        # Tiles
        for i in range(self.size):
            for j in range(self.size):
                value = self.board[i, j]
                x = board_x + TILE_GAP + j * (TILE_SIZE + TILE_GAP)
                y = board_y + TILE_GAP + i * (TILE_SIZE + TILE_GAP)

                color = TILE_COLORS.get(value, EMPTY_COLOR) if value > 0 else EMPTY_COLOR
                pygame.draw.rect(self.screen, color,
                                 (x, y, TILE_SIZE, TILE_SIZE), border_radius=6)

                if value != 0:
                    text_color = TEXT_DARK if value <= 4 else TEXT_LIGHT
                    font = self.font_tile_small if value >= 128 else self.font_tile
                    text = font.render(str(value), True, text_color)
                    text_rect = text.get_rect(
                        center=(x + TILE_SIZE // 2, y + TILE_SIZE // 2)
                    )
                    self.screen.blit(text, text_rect)

        # Sidebar
        sidebar_x = PADDING + BOARD_SIZE + PADDING
        sidebar_rect = pygame.Rect(sidebar_x, PADDING, SIDEBAR_WIDTH, BOARD_SIZE)
        pygame.draw.rect(self.screen, SIDEBAR_COLOR, sidebar_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_COLOR, sidebar_rect, 2, border_radius=8)

        cx = sidebar_x + SIDEBAR_WIDTH // 2
        y_offset = PADDING + 20

        title = self.font_large.render("2048 RL", True, TEXT_COLOR)
        self.screen.blit(title, (cx - title.get_width() // 2, y_offset))
        y_offset += 50

        pygame.draw.line(self.screen, BORDER_COLOR,
                         (sidebar_x + 15, y_offset), (sidebar_x + SIDEBAR_WIDTH - 15, y_offset))
        y_offset += 20

        labels = [
            ("Score", str(self.score)),
            ("Steps", str(self.steps)),
            ("Max Tile", str(self.max_tile())),
        ]
        for label, value in labels:
            text = self.font.render(label, True, TEXT_COLOR)
            self.screen.blit(text, (sidebar_x + 20, y_offset))
            y_offset += 25
            val = self.font_large.render(value, True, TEXT_COLOR)
            self.screen.blit(val, (cx - val.get_width() // 2, y_offset))
            y_offset += 45

        # Game over overlay
        if self.done:
            overlay = pygame.Surface((BOARD_SIZE, BOARD_SIZE), pygame.SRCALPHA)
            overlay.fill((238, 228, 218, 150))
            self.screen.blit(overlay, (board_x, board_y))
            go_text = self.font_large.render("GAME OVER", True, TEXT_DARK)
            rect = go_text.get_rect(
                center=(board_x + BOARD_SIZE // 2, board_y + BOARD_SIZE // 2 - 15)
            )
            self.screen.blit(go_text, rect)
            restart = self.font.render("Press R to restart", True, TEXT_DARK)
            rect2 = restart.get_rect(
                center=(board_x + BOARD_SIZE // 2, board_y + BOARD_SIZE // 2 + 20)
            )
            self.screen.blit(restart, rect2)

        pygame.display.flip()
        self.clock.tick(self.fps)

    def close(self):
        """Close Pygame window."""
        if self.screen is not None:
            pygame.quit()
            self.screen = None

    def handle_input(self):
        """
        Handle keyboard input (for manual play).
        Returns: action value, -1 if quit, -2 if restart, None if no input.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return -1
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return -1
                if event.key == pygame.K_r:
                    return -2
                key_map = {
                    pygame.K_UP: UP, pygame.K_w: UP,
                    pygame.K_RIGHT: RIGHT, pygame.K_d: RIGHT,
                    pygame.K_DOWN: DOWN, pygame.K_s: DOWN,
                    pygame.K_LEFT: LEFT, pygame.K_a: LEFT,
                }
                if event.key in key_map:
                    return key_map[event.key]
        return None

    @property
    def state_shape(self):
        return (NUM_CHANNELS, self.size, self.size)

    @property
    def action_size(self):
        return 4


# ---- Manual play for testing ----
if __name__ == "__main__":
    env = Game2048Env(size=4, fps=30)
    state = env.reset()
    env.render()

    while True:
        action = env.handle_input()

        if action == -1:
            break
        elif action == -2:
            state = env.reset()
        elif action is not None:
            state, reward, done = env.step(action)

        env.render()

    env.close()
