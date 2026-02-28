"""
Arena Survivor - Game Environment
Handles all game logic: agent, enemies, health packs, collisions, state transitions.
"""

import random
import math
from config import *


class Entity:
    """Base class for all entities on the grid."""
    def __init__(self, x, y, hp):
        self.x = x
        self.y = y
        self.hp = hp
        self.max_hp = hp
        self.alive = True

    @property
    def pos(self):
        return (self.x, self.y)

    def take_damage(self, dmg):
        self.hp = max(0, self.hp - dmg)
        if self.hp <= 0:
            self.alive = False


class Agent(Entity):
    """The player/AI agent."""
    def __init__(self, x, y):
        super().__init__(x, y, AGENT_MAX_HP)
        self.kills = 0
        self.total_reward = 0.0
        self.last_action_name = "NONE"
        self.last_reward = 0.0
        self.attack_cooldown = 0
        self.flash_timer = 0  # for visual effects
        self.damage_timer = 0


class Enemy(Entity):
    """An enemy entity with type-specific stats and behavior."""
    def __init__(self, x, y, enemy_type='sentinel'):
        type_config = ENEMY_TYPES[enemy_type]
        super().__init__(x, y, type_config['hp'])
        self.enemy_type = enemy_type
        self.damage = type_config['damage']
        self.move_interval = type_config['move_interval']
        self.attack_range = type_config['attack_range']
        self.attack_cooldown_max = type_config['attack_cooldown']
        self.move_timer = 0
        self.attack_cooldown = 0
        self.flash_timer = 0
        self.damage_timer = 0

    def decide_move(self, agent_pos, obstacles, enemies, grid_size):
        """Type-specific movement AI."""
        self.move_timer += 1
        if self.move_timer < self.move_interval:
            return

        self.move_timer = 0
        ax, ay = agent_pos
        dist = max(abs(self.x - ax), abs(self.y - ay))

        if self.enemy_type == 'phantom' and dist <= 1:
            # Phantom retreats when too close
            dx = 0 if self.x == ax else (-1 if ax > self.x else 1)
            dy = 0 if self.y == ay else (-1 if ay > self.y else 1)
        elif self.enemy_type == 'phantom' and dist == 2:
            # Phantom holds position at ideal range
            return
        else:
            # Standard chase (drone, sentinel, or phantom at range > 2)
            dx = 0 if self.x == ax else (1 if ax > self.x else -1)
            dy = 0 if self.y == ay else (1 if ay > self.y else -1)

        # Try direct move
        nx, ny = self.x + dx, self.y + dy
        occupied = (set(obstacles) |
                    {(e.x, e.y) for e in enemies if e.alive and e is not self} |
                    {agent_pos})

        if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in occupied:
            self.x, self.y = nx, ny
        else:
            # Try horizontal or vertical only
            for alt_dx, alt_dy in [(dx, 0), (0, dy)]:
                if alt_dx == 0 and alt_dy == 0:
                    continue
                anx, any_ = self.x + alt_dx, self.y + alt_dy
                if 0 <= anx < grid_size and 0 <= any_ < grid_size and (anx, any_) not in occupied:
                    self.x, self.y = anx, any_
                    break


class HealthPack:
    """A health pickup on the grid."""
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.active = True
        self.pulse_timer = 0

    @property
    def pos(self):
        return (self.x, self.y)


class ArenaEnvironment:
    """
    The game environment for Arena Survivor.

    State space: (near_wall, nearest_enemy_dir, nearest_enemy_dist,
                  health_bin, nearest_hp_dir, nearest_enemy_type)
    Action space: 0-7 move directions, 8 stay, 9 attack
    """

    def __init__(self):
        self.grid_size = GRID_SIZE
        self.obstacles = set(OBSTACLES)
        self.agent = None
        self.enemies = []
        self.health_packs = []
        self.step_count = 0
        self.episode_reward = 0.0
        self.spawn_timer = 0
        self.hp_spawn_timer = 0
        self.enemies_killed_total = 0
        self.episode_number = 0
        self._cached_state = None

    def reset(self):
        """Reset environment for a new episode."""
        self.step_count = 0
        self.episode_reward = 0.0
        self.spawn_timer = 0
        self.hp_spawn_timer = 0

        # Place agent at center
        self.agent = Agent(self.grid_size // 2, self.grid_size // 2)

        # Spawn initial enemies
        self.enemies = []
        for _ in range(2):
            self._spawn_enemy()

        # Spawn one health pack
        self.health_packs = []
        self._spawn_health_pack()

        return self._get_state()

    def _get_free_cell(self):
        """Find a random free cell on the grid."""
        occupied = (self.obstacles |
                    {(self.agent.x, self.agent.y)} |
                    {(e.x, e.y) for e in self.enemies if e.alive} |
                    {(h.x, h.y) for h in self.health_packs if h.active})
        free = []
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if (x, y) not in occupied:
                    free.append((x, y))
        if not free:
            return None
        return random.choice(free)

    def _spawn_enemy(self):
        """Spawn a typed enemy at a random free edge cell."""
        alive_count = sum(1 for e in self.enemies if e.alive)
        if alive_count >= MAX_ENEMIES:
            return

        # Select enemy type by weighted random
        types = list(ENEMY_TYPES.keys())
        weights = [ENEMY_TYPES[t]['spawn_weight'] for t in types]
        enemy_type = random.choices(types, weights=weights, k=1)[0]

        # Prefer edge cells for spawning
        edge_cells = []
        occupied = (self.obstacles |
                    {(self.agent.x, self.agent.y)} |
                    {(e.x, e.y) for e in self.enemies if e.alive} |
                    {(h.x, h.y) for h in self.health_packs if h.active})
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if (x, y) in occupied:
                    continue
                if x == 0 or x == self.grid_size - 1 or y == 0 or y == self.grid_size - 1:
                    edge_cells.append((x, y))
        if not edge_cells:
            cell = self._get_free_cell()
            if cell:
                edge_cells = [cell]
        if edge_cells:
            ex, ey = random.choice(edge_cells)
            self.enemies.append(Enemy(ex, ey, enemy_type))

    def _spawn_health_pack(self):
        """Spawn a health pack at a random free cell."""
        active_count = sum(1 for h in self.health_packs if h.active)
        if active_count >= MAX_HEALTH_PACKS:
            return
        cell = self._get_free_cell()
        if cell:
            self.health_packs.append(HealthPack(cell[0], cell[1]))

    def _grid_distance(self, x1, y1, x2, y2):
        """Chebyshev distance on grid."""
        return max(abs(x1 - x2), abs(y1 - y2))

    def _get_direction(self, from_x, from_y, to_x, to_y):
        """Get discrete 8-direction from one point to another."""
        dx = to_x - from_x
        dy = to_y - from_y
        if dx == 0 and dy == 0:
            return 'none'

        angle = math.atan2(-dy, dx)  # negative dy because grid y increases downward
        angle_deg = math.degrees(angle) % 360

        if 337.5 <= angle_deg or angle_deg < 22.5:
            return 'E'
        elif 22.5 <= angle_deg < 67.5:
            return 'NE'
        elif 67.5 <= angle_deg < 112.5:
            return 'N'
        elif 112.5 <= angle_deg < 157.5:
            return 'NW'
        elif 157.5 <= angle_deg < 202.5:
            return 'W'
        elif 202.5 <= angle_deg < 247.5:
            return 'SW'
        elif 247.5 <= angle_deg < 292.5:
            return 'S'
        else:
            return 'SE'

    def _get_distance_bin(self, dist):
        """Bin a distance into close/medium/far."""
        if dist <= 2:
            return 'close'
        elif dist <= 5:
            return 'medium'
        else:
            return 'far'

    def _get_health_bin(self, hp):
        """Bin health into low/medium/high."""
        if hp <= 30:
            return 'low'
        elif hp <= 65:
            return 'medium'
        else:
            return 'high'

    def _get_state(self):
        """
        Compute the discrete state tuple:
        (near_wall, nearest_enemy_dir, nearest_enemy_dist_bin,
         health_bin, nearest_hp_dir, nearest_enemy_type)

        Uses relative information instead of absolute position
        to keep the state space small (~7,776 states).
        """
        ax, ay = self.agent.x, self.agent.y

        # Near wall indicator (agent is on the edge of the grid)
        near_wall = 1 if (ax == 0 or ax == self.grid_size - 1 or
                          ay == 0 or ay == self.grid_size - 1) else 0

        # Nearest enemy
        alive_enemies = [e for e in self.enemies if e.alive]
        if alive_enemies:
            nearest_enemy = min(alive_enemies,
                                key=lambda e: self._grid_distance(ax, ay, e.x, e.y))
            ne_dir = self._get_direction(ax, ay, nearest_enemy.x, nearest_enemy.y)
            ne_dist = self._grid_distance(ax, ay, nearest_enemy.x, nearest_enemy.y)
            ne_dist_bin = self._get_distance_bin(ne_dist)
            ne_type = nearest_enemy.enemy_type
        else:
            ne_dir = 'none'
            ne_dist_bin = 'none'
            ne_type = 'none'

        # Health bin
        h_bin = self._get_health_bin(self.agent.hp)

        # Nearest health pack
        active_packs = [h for h in self.health_packs if h.active]
        if active_packs:
            nearest_hp = min(active_packs,
                             key=lambda h: self._grid_distance(ax, ay, h.x, h.y))
            hp_dir = self._get_direction(ax, ay, nearest_hp.x, nearest_hp.y)
        else:
            hp_dir = 'none'

        state = (near_wall,
                 DIRECTION_MAP[ne_dir],
                 DISTANCE_BINS[ne_dist_bin],
                 HEALTH_BINS[h_bin],
                 DIRECTION_MAP[hp_dir],
                 ENEMY_TYPE_BINS[ne_type])
        self._cached_state = state
        return state

    def step(self, action):
        """
        Execute one step in the environment.
        Returns: (next_state, reward, done, info)
        """
        self.step_count += 1
        reward = REWARD_SURVIVE_STEP
        done = False
        info = {'event': 'none'}

        ax_old, ay_old = self.agent.x, self.agent.y

        # ---- Agent action ----
        if action <= 7:
            # Movement
            dx, dy = DIRECTION_VECTORS[action]
            nx, ny = self.agent.x + dx, self.agent.y + dy
            occupied = self.obstacles | {(e.x, e.y) for e in self.enemies if e.alive}

            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size and (nx, ny) not in occupied:
                self.agent.x, self.agent.y = nx, ny
                self.agent.last_action_name = ACTIONS[action]

                # Shaping reward: approach/flee based on health
                alive_enemies = [e for e in self.enemies if e.alive]
                if alive_enemies:
                    nearest = min(alive_enemies,
                                  key=lambda e: self._grid_distance(self.agent.x, self.agent.y, e.x, e.y))
                    old_dist = self._grid_distance(ax_old, ay_old, nearest.x, nearest.y)
                    new_dist = self._grid_distance(self.agent.x, self.agent.y, nearest.x, nearest.y)

                    if self.agent.hp > 50 and new_dist < old_dist:
                        reward += REWARD_APPROACH_ENEMY_HEALTHY
                    elif self.agent.hp <= 30 and new_dist > old_dist:
                        reward += REWARD_FLEE_ENEMY_LOW_HP
                    elif 30 < self.agent.hp <= 50 and new_dist > old_dist:
                        reward += REWARD_CAUTIOUS_FLEE
            else:
                reward += REWARD_HIT_WALL
                self.agent.last_action_name = "BLOCKED"
                info['event'] = 'hit_wall'

        elif action == 8:
            # Stay
            self.agent.last_action_name = "STAY"

        elif action == 9:
            # Attack nearest enemy
            self.agent.last_action_name = "ATTACK"
            alive_enemies = [e for e in self.enemies if e.alive]
            if alive_enemies:
                nearest = min(alive_enemies,
                              key=lambda e: self._grid_distance(self.agent.x, self.agent.y, e.x, e.y))
                dist = self._grid_distance(self.agent.x, self.agent.y, nearest.x, nearest.y)
                if dist <= AGENT_ATTACK_RANGE:
                    nearest.take_damage(AGENT_ATTACK_DAMAGE)
                    nearest.damage_timer = 8
                    self.agent.flash_timer = 6
                    if not nearest.alive:
                        reward += REWARD_KILL_ENEMY
                        self.agent.kills += 1
                        self.enemies_killed_total += 1
                        info['event'] = 'kill'
                    else:
                        reward += REWARD_HIT_ENEMY
                        info['event'] = 'hit_enemy'
                else:
                    reward += REWARD_MISS_ATTACK
                    info['event'] = 'miss'
            else:
                reward += REWARD_MISS_ATTACK
                info['event'] = 'miss'

        # ---- Pick up health packs ----
        for hp_pack in self.health_packs:
            if hp_pack.active and hp_pack.x == self.agent.x and hp_pack.y == self.agent.y:
                hp_pack.active = False
                heal = min(HEALTH_PACK_HEAL, self.agent.max_hp - self.agent.hp)
                self.agent.hp += heal
                reward += REWARD_PICKUP_HEALTH
                info['event'] = 'heal'

        # ---- Enemy actions ----
        for enemy in self.enemies:
            if not enemy.alive:
                continue
            enemy.decide_move(self.agent.pos, self.obstacles, self.enemies, self.grid_size)
            # Enemy attack if in range and cooldown ready
            if enemy.attack_cooldown > 0:
                enemy.attack_cooldown -= 1
            else:
                dist = self._grid_distance(self.agent.x, self.agent.y, enemy.x, enemy.y)
                if dist <= enemy.attack_range:
                    self.agent.take_damage(enemy.damage)
                    self.agent.damage_timer = 8
                    enemy.flash_timer = 6
                    enemy.attack_cooldown = enemy.attack_cooldown_max
                    reward += REWARD_TAKE_DAMAGE
                    info['event'] = 'take_damage'
                    if not self.agent.alive:
                        reward += REWARD_DEATH
                        done = True
                        info['event'] = 'death'
                        break

        # ---- Spawning ----
        self.spawn_timer += 1
        if self.spawn_timer >= ENEMY_SPAWN_INTERVAL:
            self.spawn_timer = 0
            self._spawn_enemy()

        self.hp_spawn_timer += 1
        if self.hp_spawn_timer >= HEALTH_PACK_SPAWN_INTERVAL:
            self.hp_spawn_timer = 0
            self._spawn_health_pack()

        # ---- Clean up dead entities ----
        self.enemies = [e for e in self.enemies if e.alive]
        self.health_packs = [h for h in self.health_packs if h.active]

        # ---- Check max steps ----
        if self.step_count >= MAX_STEPS_PER_EPISODE:
            done = True

        # ---- Update reward tracking ----
        self.agent.last_reward = reward
        self.agent.total_reward += reward
        self.episode_reward = self.agent.total_reward

        next_state = self._get_state()
        return next_state, reward, done, info

    def get_display_info(self):
        """Return info dict for rendering."""
        if self._cached_state is not None:
            state = self._cached_state
        else:
            state = self._get_state()
        alive_enemies = [e for e in self.enemies if e.alive]

        # Decode state for display
        dir_names = {v: k for k, v in DIRECTION_MAP.items()}
        dist_names = {v: k for k, v in DISTANCE_BINS.items()}
        health_names = {v: k for k, v in HEALTH_BINS.items()}
        type_names = {v: k for k, v in ENEMY_TYPE_BINS.items()}

        return {
            'state': state,
            'agent_pos': (self.agent.x, self.agent.y),
            'agent_hp': self.agent.hp,
            'agent_max_hp': self.agent.max_hp,
            'kills': self.agent.kills,
            'step': self.step_count,
            'action': self.agent.last_action_name,
            'reward': self.agent.last_reward,
            'total_reward': self.agent.total_reward,
            'enemies_alive': len(alive_enemies),
            'near_wall': 'YES' if state[0] == 1 else 'NO',
            'nearest_enemy_dir': dir_names.get(state[1], '?'),
            'nearest_enemy_dist': dist_names.get(state[2], '?'),
            'health_bin': health_names.get(state[3], '?'),
            'nearest_hp_dir': dir_names.get(state[4], '?'),
            'nearest_enemy_type': type_names.get(state[5], '?'),
        }
