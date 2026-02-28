"""
Arena Survivor - Configuration
Cyberpunk / Sci-Fi themed arena survival game with Q-Learning AI
"""

# ============================================================
# DISPLAY SETTINGS
# ============================================================
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
FPS = 60

# Arena grid
GRID_SIZE = 11  # 11x11 grid
CELL_SIZE = 52
ARENA_OFFSET_X = 40
ARENA_OFFSET_Y = 75

# ============================================================
# CYBERPUNK COLOR PALETTE
# ============================================================
# Backgrounds
COLOR_BG_DARK = (8, 8, 18)
COLOR_BG_PANEL = (12, 12, 30)
COLOR_BG_CELL = (15, 15, 35)
COLOR_BG_CELL_ALT = (18, 18, 42)

# Neon accents
COLOR_NEON_CYAN = (0, 255, 255)
COLOR_NEON_MAGENTA = (255, 0, 200)
COLOR_NEON_PINK = (255, 50, 150)
COLOR_NEON_BLUE = (30, 144, 255)
COLOR_NEON_GREEN = (0, 255, 128)
COLOR_NEON_YELLOW = (255, 255, 0)
COLOR_NEON_ORANGE = (255, 140, 0)
COLOR_NEON_RED = (255, 30, 60)
COLOR_NEON_PURPLE = (180, 50, 255)

# Grid lines
COLOR_GRID_LINE = (30, 30, 70)
COLOR_GRID_HIGHLIGHT = (50, 50, 100)

# UI
COLOR_TEXT_PRIMARY = (220, 220, 240)
COLOR_TEXT_DIM = (120, 120, 160)
COLOR_TEXT_ACCENT = (0, 255, 255)
COLOR_PANEL_BORDER = (40, 40, 90)
COLOR_HEALTH_BAR_BG = (30, 10, 10)

# Entity colors
COLOR_AGENT = (0, 255, 255)           # Cyan for agent
COLOR_AGENT_GLOW = (0, 180, 255)
COLOR_ENEMY = (255, 50, 80)           # Red (legacy, sentinel default)
COLOR_ENEMY_GLOW = (255, 0, 60)
COLOR_HEALTH_PACK = (0, 255, 128)     # Green for health pack
COLOR_HEALTH_PACK_GLOW = (0, 200, 100)
COLOR_ATTACK_FLASH = (255, 255, 100)
COLOR_DAMAGE_FLASH = (255, 0, 0)

# Per-type enemy colors
COLOR_ENEMY_DRONE = (255, 140, 0)          # Orange
COLOR_ENEMY_DRONE_OUTLINE = (255, 180, 80)
COLOR_ENEMY_SENTINEL = (255, 50, 80)       # Red
COLOR_ENEMY_SENTINEL_OUTLINE = (255, 100, 100)
COLOR_ENEMY_PHANTOM = (180, 50, 255)       # Purple
COLOR_ENEMY_PHANTOM_OUTLINE = (220, 120, 255)

# ============================================================
# GAME SETTINGS
# ============================================================
AGENT_MAX_HP = 100
AGENT_ATTACK_DAMAGE = 35
AGENT_ATTACK_RANGE = 2  # grid cells

ENEMY_MAX_HP = 50           # legacy default (superseded by ENEMY_TYPES)
ENEMY_ATTACK_DAMAGE = 10
ENEMY_ATTACK_RANGE = 1      # grid cells (melee)
ENEMY_MOVE_INTERVAL = 3     # enemy moves every N agent steps
ENEMY_ATTACK_COOLDOWN = 2   # steps between enemy attacks

# ---- Enemy type definitions ----
ENEMY_TYPES = {
    'drone': {
        'name': 'Drone',
        'hp': 30,
        'damage': 8,
        'move_interval': 2,   # fast
        'attack_range': 1,
        'attack_cooldown': 2,
        'spawn_weight': 40,
    },
    'sentinel': {
        'name': 'Sentinel',
        'hp': 60,
        'damage': 10,
        'move_interval': 3,   # normal
        'attack_range': 1,
        'attack_cooldown': 2,
        'spawn_weight': 35,
    },
    'phantom': {
        'name': 'Phantom',
        'hp': 40,
        'damage': 12,
        'move_interval': 4,   # slow
        'attack_range': 2,    # ranged!
        'attack_cooldown': 3,
        'spawn_weight': 25,
    },
}

MAX_ENEMIES = 3
ENEMY_SPAWN_INTERVAL = 15  # steps between spawns
HEALTH_PACK_SPAWN_INTERVAL = 25
HEALTH_PACK_HEAL = 30
MAX_HEALTH_PACKS = 2

MAX_STEPS_PER_EPISODE = 300

# Obstacles (fixed positions on grid)
OBSTACLES = [
    (2, 2), (2, 8), (8, 2), (8, 8),
    (5, 0), (5, 10), (0, 5), (10, 5),
    (3, 5), (7, 5), (5, 3), (5, 7),
]

# ============================================================
# Q-LEARNING HYPERPARAMETERS
# ============================================================
LEARNING_RATE = 0.15         # alpha (initial)
LEARNING_RATE_MIN = 0.01     # minimum learning rate
LEARNING_RATE_DECAY = 0.9998 # alpha decay per episode
DISCOUNT_FACTOR = 0.95       # gamma
EPSILON_START = 1.0          # initial exploration rate
EPSILON_MIN = 0.05           # minimum exploration rate
EPSILON_DECAY = 0.9997       # decay per episode (reaches min in ~10000 eps)

RANDOM_SEED = 42             # for reproducible training (set None to disable)
NUM_TRAINING_EPISODES = 10000
DISPLAY_TRAINING_EVERY = 1000  # show game every N episodes during training

# ============================================================
# STATE DISCRETIZATION
# ============================================================
# Near wall: 0 (no) / 1 (yes) = 2
# Nearest enemy direction: 8 directions + none = 9
# Nearest enemy distance: close(1)/medium(2)/far(3)/none(0) = 4
# Agent health: low(0)/medium(1)/high(2) = 3
# Nearest health pack direction: 8 directions + none = 9
# Nearest enemy type: none/drone/sentinel/phantom = 4
# Total states: 2 * 9 * 4 * 3 * 9 * 4 = 7,776

DIRECTION_MAP = {
    'none': 0,
    'N': 1, 'NE': 2, 'E': 3, 'SE': 4,
    'S': 5, 'SW': 6, 'W': 7, 'NW': 8,
}

DISTANCE_BINS = {
    'none': 0,
    'close': 1,    # distance <= 2
    'medium': 2,   # distance <= 5
    'far': 3,      # distance > 5
}

HEALTH_BINS = {
    'low': 0,      # hp <= 30
    'medium': 1,   # hp <= 65
    'high': 2,     # hp > 65
}

ENEMY_TYPE_BINS = {
    'none': 0,
    'drone': 1,
    'sentinel': 2,
    'phantom': 3,
}

# ============================================================
# ACTION SPACE
# ============================================================
# 0-7: Move in 8 directions, 8: Stay, 9: Attack nearest enemy
ACTIONS = {
    0: 'MOVE_N',
    1: 'MOVE_NE',
    2: 'MOVE_E',
    3: 'MOVE_SE',
    4: 'MOVE_S',
    5: 'MOVE_SW',
    6: 'MOVE_W',
    7: 'MOVE_NW',
    8: 'STAY',
    9: 'ATTACK',
}
NUM_ACTIONS = len(ACTIONS)

# Direction vectors (dx, dy) for movement
DIRECTION_VECTORS = {
    0: (0, -1),   # N
    1: (1, -1),   # NE
    2: (1, 0),    # E
    3: (1, 1),    # SE
    4: (0, 1),    # S
    5: (-1, 1),   # SW
    6: (-1, 0),   # W
    7: (-1, -1),  # NW
}

# ============================================================
# REWARD FUNCTION
# ============================================================
REWARD_KILL_ENEMY = 20.0
REWARD_HIT_ENEMY = 5.0
REWARD_PICKUP_HEALTH = 5.0
REWARD_SURVIVE_STEP = 0.1
REWARD_HIT_WALL = -1.0
REWARD_TAKE_DAMAGE = -8.0
REWARD_DEATH = -30.0
REWARD_MISS_ATTACK = -0.5
REWARD_APPROACH_ENEMY_HEALTHY = 0.3    # when HP > 50, getting closer is ok
REWARD_FLEE_ENEMY_LOW_HP = 0.3         # when HP <= 30, moving away is good
REWARD_CAUTIOUS_FLEE = 0.15            # when 30 < HP <= 50, slight flee reward
