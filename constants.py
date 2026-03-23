# Actions
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTION_NAMES = ["Up", "Right", "Down", "Left"]
NUM_ACTIONS = 4

# State: each channel = binary mask for 2^k (k=1..NUM_CHANNELS)
NUM_CHANNELS = 16  # covers up to 2^16 = 65536

# Layout
TILE_SIZE = 110
TILE_GAP = 12
HEADER_HEIGHT = 90
SIDEBAR_WIDTH = 200
PADDING = 15
BOARD_SIZE = TILE_GAP + 4 * (TILE_SIZE + TILE_GAP)

# Colors
BG_COLOR = (250, 248, 239)
BOARD_COLOR = (187, 173, 160)
SIDEBAR_COLOR = (40, 40, 45)
BORDER_COLOR = (60, 60, 65)
TEXT_COLOR = (235, 235, 235)
TEXT_DARK = (119, 110, 101)
TEXT_LIGHT = (249, 246, 242)
EMPTY_COLOR = (205, 193, 180)

TILE_COLORS = {
    2:    (238, 228, 218),
    4:    (237, 224, 200),
    8:    (242, 177, 121),
    16:   (245, 149, 99),
    32:   (246, 124, 95),
    64:   (246, 94, 59),
    128:  (237, 207, 114),
    256:  (237, 204, 97),
    512:  (237, 200, 80),
    1024: (237, 197, 63),
    2048: (237, 194, 46),
}
