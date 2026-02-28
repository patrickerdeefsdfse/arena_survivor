"""
Arena Survivor - Renderer
Cyberpunk-themed Pygame renderer with neon effects, glow, and HUD.
"""

import pygame
import math
from config import *


class CyberpunkRenderer:
    """Renders the game with a cyberpunk/sci-fi aesthetic."""

    def __init__(self, screen):
        self.screen = screen
        self.font_large = pygame.font.SysFont("Consolas", 28, bold=True)
        self.font_medium = pygame.font.SysFont("Consolas", 18)
        self.font_small = pygame.font.SysFont("Consolas", 14)
        self.font_tiny = pygame.font.SysFont("Consolas", 11)
        self.frame_count = 0

        # Pre-create glow surfaces
        self._create_glow_surfaces()

    def _create_glow_surfaces(self):
        """Pre-render glow effects for performance."""
        self.glow_cache = {}
        glow_defs = [
            (COLOR_NEON_CYAN, 'agent'),
            (COLOR_NEON_RED, 'enemy'),
            (COLOR_NEON_GREEN, 'health'),
            (COLOR_NEON_MAGENTA, 'attack'),
            (COLOR_ENEMY_DRONE, 'enemy_drone'),
            (COLOR_ENEMY_SENTINEL, 'enemy_sentinel'),
            (COLOR_ENEMY_PHANTOM, 'enemy_phantom'),
        ]
        for color, name in glow_defs:
            size = CELL_SIZE + 20
            surf = pygame.Surface((size, size), pygame.SRCALPHA)
            for r in range(size // 2, 0, -2):
                alpha = max(5, int(40 * (r / (size // 2))))
                c = (*color[:3], alpha)
                pygame.draw.circle(surf, c, (size // 2, size // 2), r)
            self.glow_cache[name] = surf

    def _grid_to_pixel(self, gx, gy):
        """Convert grid coordinates to pixel coordinates (center of cell)."""
        px = ARENA_OFFSET_X + gx * CELL_SIZE + CELL_SIZE // 2
        py = ARENA_OFFSET_Y + gy * CELL_SIZE + CELL_SIZE // 2
        return px, py

    def _draw_neon_rect(self, surface, color, rect, width=1, glow_radius=3):
        """Draw a rectangle with neon glow effect."""
        pygame.draw.rect(surface, color, rect, width)
        # Subtle glow
        glow_color = (*color[:3], 30)
        glow_rect = rect.inflate(glow_radius * 2, glow_radius * 2)
        glow_surf = pygame.Surface(glow_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(glow_surf, glow_color, glow_surf.get_rect(), width + 2)
        surface.blit(glow_surf, glow_rect.topleft)

    def render(self, env, agent=None, mode='play', extra_info=None):
        """
        Render the full game frame.
        
        Args:
            env: ArenaEnvironment instance
            agent: QLearningAgent instance (for Q-value display)
            mode: 'play', 'train', or 'menu'
            extra_info: dict with additional display info
        """
        self.frame_count += 1
        self.screen.fill(COLOR_BG_DARK)

        self._draw_grid(env)
        self._draw_obstacles(env)
        self._draw_health_packs(env)
        self._draw_enemies(env)
        self._draw_agent(env)
        self._draw_attack_effects(env)
        self._draw_hud(env, agent, mode, extra_info)
        self._draw_title_bar(mode, extra_info)

    def _draw_grid(self, env):
        """Draw the arena grid with cyberpunk styling."""
        # Arena background
        arena_w = GRID_SIZE * CELL_SIZE
        arena_h = GRID_SIZE * CELL_SIZE
        arena_rect = pygame.Rect(ARENA_OFFSET_X - 2, ARENA_OFFSET_Y - 2,
                                  arena_w + 4, arena_h + 4)
        pygame.draw.rect(self.screen, COLOR_BG_PANEL, arena_rect)

        # Grid cells with alternating pattern
        for gx in range(GRID_SIZE):
            for gy in range(GRID_SIZE):
                px = ARENA_OFFSET_X + gx * CELL_SIZE
                py = ARENA_OFFSET_Y + gy * CELL_SIZE
                color = COLOR_BG_CELL if (gx + gy) % 2 == 0 else COLOR_BG_CELL_ALT
                pygame.draw.rect(self.screen, color,
                                 (px, py, CELL_SIZE, CELL_SIZE))

        # Grid lines
        for i in range(GRID_SIZE + 1):
            x = ARENA_OFFSET_X + i * CELL_SIZE
            pygame.draw.line(self.screen, COLOR_GRID_LINE,
                             (x, ARENA_OFFSET_Y), (x, ARENA_OFFSET_Y + arena_h))
            y = ARENA_OFFSET_Y + i * CELL_SIZE
            pygame.draw.line(self.screen, COLOR_GRID_LINE,
                             (ARENA_OFFSET_X, y), (ARENA_OFFSET_X + arena_w, y))

        # Neon border
        self._draw_neon_rect(self.screen, COLOR_NEON_CYAN, arena_rect, 2, 5)

        # Scan line effect (subtle)
        scan_y = (self.frame_count * 2) % arena_h
        scan_rect = pygame.Rect(ARENA_OFFSET_X, ARENA_OFFSET_Y + scan_y, arena_w, 2)
        scan_surf = pygame.Surface(scan_rect.size, pygame.SRCALPHA)
        scan_surf.fill((*COLOR_NEON_CYAN[:3], 15))
        self.screen.blit(scan_surf, scan_rect.topleft)

    def _draw_obstacles(self, env):
        """Draw obstacles as cyberpunk barriers."""
        for ox, oy in env.obstacles:
            px = ARENA_OFFSET_X + ox * CELL_SIZE
            py = ARENA_OFFSET_Y + oy * CELL_SIZE

            # Dark metallic block
            pygame.draw.rect(self.screen, (25, 25, 50),
                             (px + 2, py + 2, CELL_SIZE - 4, CELL_SIZE - 4))
            # Edge highlight
            pygame.draw.rect(self.screen, (50, 50, 100),
                             (px + 2, py + 2, CELL_SIZE - 4, CELL_SIZE - 4), 1)
            # Corner accents
            for cx, cy in [(px + 4, py + 4), (px + CELL_SIZE - 6, py + 4),
                           (px + 4, py + CELL_SIZE - 6), (px + CELL_SIZE - 6, py + CELL_SIZE - 6)]:
                pygame.draw.rect(self.screen, COLOR_NEON_PURPLE, (cx, cy, 2, 2))

    def _draw_agent(self, env):
        """Draw the agent as a cyber mech with glow."""
        if not env.agent.alive:
            return

        px, py = self._grid_to_pixel(env.agent.x, env.agent.y)

        # Glow effect
        glow = self.glow_cache['agent']
        glow_rect = glow.get_rect(center=(px, py))
        self.screen.blit(glow, glow_rect)

        # Pulsing effect
        pulse = math.sin(self.frame_count * 0.1) * 2
        s = int(CELL_SIZE * 0.38 + pulse)

        # Damage flash
        if env.agent.damage_timer > 0:
            env.agent.damage_timer -= 1
            color = COLOR_DAMAGE_FLASH
            outline = (255, 150, 150)
        elif env.agent.flash_timer > 0:
            env.agent.flash_timer -= 1
            color = COLOR_ATTACK_FLASH
            outline = (255, 255, 200)
        else:
            color = COLOR_AGENT
            outline = COLOR_AGENT_GLOW

        # --- Cyber mech body ---
        # Torso (wide trapezoid)
        torso = [
            (px - s * 0.6, py - s * 0.15),   # top-left
            (px + s * 0.6, py - s * 0.15),   # top-right
            (px + s * 0.45, py + s * 0.55),  # bottom-right
            (px - s * 0.45, py + s * 0.55),  # bottom-left
        ]
        torso = [(int(x), int(y)) for x, y in torso]
        pygame.draw.polygon(self.screen, color, torso)
        pygame.draw.polygon(self.screen, outline, torso, 2)

        # Shoulders (wider rectangles on each side)
        lsh = [(px - s * 0.85, py - s * 0.25), (px - s * 0.45, py - s * 0.25),
               (px - s * 0.5, py + s * 0.05), (px - s * 0.85, py + s * 0.05)]
        rsh = [(px + s * 0.45, py - s * 0.25), (px + s * 0.85, py - s * 0.25),
               (px + s * 0.85, py + s * 0.05), (px + s * 0.5, py + s * 0.05)]
        for sh in [lsh, rsh]:
            sh = [(int(x), int(y)) for x, y in sh]
            pygame.draw.polygon(self.screen, color, sh)
            pygame.draw.polygon(self.screen, outline, sh, 1)

        # Head (small trapezoid on top)
        head = [
            (px - s * 0.3, py - s * 0.15),
            (px + s * 0.3, py - s * 0.15),
            (px + s * 0.2, py - s * 0.55),
            (px - s * 0.2, py - s * 0.55),
        ]
        head = [(int(x), int(y)) for x, y in head]
        pygame.draw.polygon(self.screen, color, head)
        pygame.draw.polygon(self.screen, outline, head, 2)

        # Visor (glowing horizontal slit on head)
        visor_y = int(py - s * 0.38)
        visor_x1 = int(px - s * 0.18)
        visor_x2 = int(px + s * 0.18)
        visor_color = (255, 255, 255) if env.agent.damage_timer > 0 else COLOR_NEON_CYAN
        pygame.draw.line(self.screen, visor_color, (visor_x1, visor_y), (visor_x2, visor_y), 3)

        # Core (glowing circle in center of torso)
        core_y = int(py + s * 0.15)
        core_pulse = int(3 + math.sin(self.frame_count * 0.15) * 1.5)
        core_color = (255, 255, 255) if env.agent.flash_timer > 0 else COLOR_NEON_CYAN
        pygame.draw.circle(self.screen, core_color, (px, core_y), core_pulse)

        # Legs (two small rectangles)
        for lx in [int(px - s * 0.25), int(px + s * 0.15)]:
            leg_top = int(py + s * 0.55)
            leg_bot = int(py + s * 0.8)
            pygame.draw.line(self.screen, outline, (lx, leg_top), (lx, leg_bot), 3)

        # HP bar above agent
        bar_w = CELL_SIZE - 8
        bar_h = 4
        bar_x = px - bar_w // 2
        bar_y = int(py - s * 0.55) - 8
        hp_ratio = env.agent.hp / env.agent.max_hp
        hp_color = COLOR_NEON_GREEN if hp_ratio > 0.5 else (COLOR_NEON_YELLOW if hp_ratio > 0.25 else COLOR_NEON_RED)
        pygame.draw.rect(self.screen, COLOR_HEALTH_BAR_BG, (bar_x, bar_y, bar_w, bar_h))
        pygame.draw.rect(self.screen, hp_color, (bar_x, bar_y, int(bar_w * hp_ratio), bar_h))

    def _draw_enemies(self, env):
        """Draw enemies with type-specific visuals."""
        for enemy in env.enemies:
            if not enemy.alive:
                continue

            px, py = self._grid_to_pixel(enemy.x, enemy.y)

            # Type-specific glow
            glow_key = f'enemy_{enemy.enemy_type}'
            glow = self.glow_cache.get(glow_key, self.glow_cache['enemy'])
            glow_rect = glow.get_rect(center=(px, py))
            self.screen.blit(glow, glow_rect)

            # Damage / attack flash override
            if enemy.damage_timer > 0:
                enemy.damage_timer -= 1
                flash = 'damage'
            elif enemy.flash_timer > 0:
                enemy.flash_timer -= 1
                flash = 'attack'
            else:
                flash = None

            # Dispatch to type-specific drawing
            if enemy.enemy_type == 'drone':
                self._draw_enemy_drone(px, py, flash)
            elif enemy.enemy_type == 'phantom':
                self._draw_enemy_phantom(px, py, flash)
            else:
                self._draw_enemy_sentinel(px, py, flash)

            # Type label letter
            type_letter = enemy.enemy_type[0].upper()
            letter_surf = self.font_tiny.render(type_letter, True, (255, 255, 255))
            self.screen.blit(letter_surf, (px - 3, py + int(CELL_SIZE * 0.28)))

            # HP bar
            bar_w = CELL_SIZE - 12
            bar_h = 3
            bar_x = px - bar_w // 2
            bar_y = py - int(CELL_SIZE * 0.38) - 8
            hp_ratio = enemy.hp / enemy.max_hp
            type_colors = {
                'drone': COLOR_ENEMY_DRONE,
                'sentinel': COLOR_ENEMY_SENTINEL,
                'phantom': COLOR_ENEMY_PHANTOM,
            }
            bar_color = type_colors.get(enemy.enemy_type, COLOR_NEON_RED)
            pygame.draw.rect(self.screen, COLOR_HEALTH_BAR_BG, (bar_x, bar_y, bar_w, bar_h))
            pygame.draw.rect(self.screen, bar_color, (bar_x, bar_y, int(bar_w * hp_ratio), bar_h))

    def _draw_enemy_drone(self, px, py, flash):
        """Draw a Drone: fast arrow/triangle with thruster lines."""
        s = int(CELL_SIZE * 0.32)

        if flash == 'damage':
            color, outline = (255, 255, 255), (255, 200, 200)
        elif flash == 'attack':
            color, outline = COLOR_ATTACK_FLASH, (255, 255, 200)
        else:
            color, outline = COLOR_ENEMY_DRONE, COLOR_ENEMY_DRONE_OUTLINE

        # Downward-pointing arrow / triangle body
        body = [
            (px, py - s),              # top point (nose)
            (px + s * 0.8, py + s * 0.5),   # bottom-right
            (px + s * 0.2, py + s * 0.2),   # inner-right
            (px - s * 0.2, py + s * 0.2),   # inner-left
            (px - s * 0.8, py + s * 0.5),   # bottom-left
        ]
        body = [(int(x), int(y)) for x, y in body]
        pygame.draw.polygon(self.screen, color, body)
        pygame.draw.polygon(self.screen, outline, body, 2)

        # Thruster lines (flicker)
        flicker = int(math.sin(self.frame_count * 0.4) * 3)
        for tx in [int(px - s * 0.4), int(px + s * 0.4)]:
            ty_top = int(py + s * 0.5)
            ty_bot = int(py + s * 0.7 + flicker)
            pygame.draw.line(self.screen, COLOR_NEON_YELLOW, (tx, ty_top), (tx, ty_bot), 2)

        # Cockpit dot
        pygame.draw.circle(self.screen, (255, 255, 200), (px, int(py - s * 0.2)), 3)

    def _draw_enemy_sentinel(self, px, py, flash):
        """Draw a Sentinel: hexagon with inner crosshair."""
        s = int(CELL_SIZE * 0.32)

        if flash == 'damage':
            color, outline = (255, 255, 255), (255, 150, 150)
        elif flash == 'attack':
            color, outline = COLOR_ATTACK_FLASH, (255, 255, 200)
        else:
            color, outline = COLOR_ENEMY_SENTINEL, COLOR_ENEMY_SENTINEL_OUTLINE

        # Hexagon
        points = []
        for i in range(6):
            angle = math.radians(60 * i - 30)
            x = px + int(s * math.cos(angle))
            y = py + int(s * math.sin(angle))
            points.append((x, y))
        pygame.draw.polygon(self.screen, color, points)
        pygame.draw.polygon(self.screen, outline, points, 2)

        # Inner crosshair
        ch_s = s // 2
        ch_color = (200, 200, 200) if flash else (180, 60, 80)
        pygame.draw.line(self.screen, ch_color, (px - ch_s, py), (px + ch_s, py), 1)
        pygame.draw.line(self.screen, ch_color, (px, py - ch_s), (px, py + ch_s), 1)
        pygame.draw.circle(self.screen, ch_color, (px, py), ch_s // 2, 1)

    def _draw_enemy_phantom(self, px, py, flash):
        """Draw a Phantom: diamond with antennae and pulsing eye."""
        s = int(CELL_SIZE * 0.34)

        if flash == 'damage':
            color, outline = (255, 255, 255), (220, 180, 255)
        elif flash == 'attack':
            color, outline = COLOR_ATTACK_FLASH, (255, 255, 200)
        else:
            color, outline = COLOR_ENEMY_PHANTOM, COLOR_ENEMY_PHANTOM_OUTLINE

        # Diamond body
        diamond = [
            (px, py - s),       # top
            (px + s * 0.7, py), # right
            (px, py + s),       # bottom
            (px - s * 0.7, py), # left
        ]
        diamond = [(int(x), int(y)) for x, y in diamond]
        pygame.draw.polygon(self.screen, color, diamond)
        pygame.draw.polygon(self.screen, outline, diamond, 2)

        # Antennae (two lines from top)
        ant_base = (px, int(py - s))
        pygame.draw.line(self.screen, outline,
                         ant_base, (int(px - s * 0.4), int(py - s * 1.3)), 2)
        pygame.draw.line(self.screen, outline,
                         ant_base, (int(px + s * 0.4), int(py - s * 1.3)), 2)
        # Antenna tips
        pygame.draw.circle(self.screen, COLOR_NEON_PURPLE,
                           (int(px - s * 0.4), int(py - s * 1.3)), 2)
        pygame.draw.circle(self.screen, COLOR_NEON_PURPLE,
                           (int(px + s * 0.4), int(py - s * 1.3)), 2)

        # Pulsing eye in center
        eye_pulse = int(3 + math.sin(self.frame_count * 0.12) * 2)
        eye_color = (255, 255, 255) if flash else (255, 200, 255)
        pygame.draw.circle(self.screen, eye_color, (px, py), eye_pulse)

    def _draw_health_packs(self, env):
        """Draw health packs with green glow and rotating border."""
        for hp_pack in env.health_packs:
            if not hp_pack.active:
                continue

            px, py = self._grid_to_pixel(hp_pack.x, hp_pack.y)

            # Glow
            glow = self.glow_cache['health']
            glow_rect = glow.get_rect(center=(px, py))
            self.screen.blit(glow, glow_rect)

            # Pulsing
            hp_pack.pulse_timer += 1
            pulse = math.sin(hp_pack.pulse_timer * 0.08) * 2
            size = int(8 + pulse)

            # Cross shape
            pygame.draw.rect(self.screen, COLOR_HEALTH_PACK,
                             (px - size, py - 3, size * 2, 6))
            pygame.draw.rect(self.screen, COLOR_HEALTH_PACK,
                             (px - 3, py - size, 6, size * 2))
            # Cross border
            pygame.draw.rect(self.screen, (255, 255, 255),
                             (px - size, py - 3, size * 2, 6), 1)
            pygame.draw.rect(self.screen, (255, 255, 255),
                             (px - 3, py - size, 6, size * 2), 1)

            # Rotating diamond border around the cross
            rot_angle = self.frame_count * 0.04
            r = size + 6
            rot_points = []
            for i in range(4):
                a = rot_angle + math.pi / 2 * i
                rx = px + int(r * math.cos(a))
                ry = py + int(r * math.sin(a))
                rot_points.append((rx, ry))
            pygame.draw.polygon(self.screen, COLOR_HEALTH_PACK_GLOW, rot_points, 2)

    def _draw_attack_effects(self, env):
        """Draw attack range indicator and effects."""
        if env.agent.last_action_name == "ATTACK" and env.agent.flash_timer > 0:
            px, py = self._grid_to_pixel(env.agent.x, env.agent.y)
            radius = AGENT_ATTACK_RANGE * CELL_SIZE
            # Attack range circle
            surf = pygame.Surface((radius * 2 + 4, radius * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(surf, (*COLOR_NEON_MAGENTA[:3], 40),
                               (radius + 2, radius + 2), radius)
            pygame.draw.circle(surf, (*COLOR_NEON_MAGENTA[:3], 100),
                               (radius + 2, radius + 2), radius, 2)
            self.screen.blit(surf, (px - radius - 2, py - radius - 2))

    def _draw_title_bar(self, mode, extra_info):
        """Draw the top title bar."""
        # Background bar
        bar_rect = pygame.Rect(0, 0, WINDOW_WIDTH, 65)
        pygame.draw.rect(self.screen, COLOR_BG_PANEL, bar_rect)
        pygame.draw.line(self.screen, COLOR_NEON_CYAN, (0, 65), (WINDOW_WIDTH, 65), 1)

        # Title
        title = self.font_large.render("ARENA SURVIVOR", True, COLOR_NEON_CYAN)
        self.screen.blit(title, (ARENA_OFFSET_X, 8))

        # Subtitle
        sub = "// CYBERPUNK Q-LEARNING COMBAT ARENA"
        subtitle = self.font_small.render(sub, True, COLOR_TEXT_DIM)
        self.screen.blit(subtitle, (ARENA_OFFSET_X, 40))

        # Mode indicator
        mode_text = mode.upper()
        if extra_info and 'episode' in extra_info:
            mode_text += f"  EP: {extra_info['episode']}"
        mode_surf = self.font_medium.render(mode_text, True, COLOR_NEON_MAGENTA)
        self.screen.blit(mode_surf, (WINDOW_WIDTH - 300, 12))

        if extra_info and 'epsilon' in extra_info:
            eps_text = f"eps = {extra_info['epsilon']:.4f}"
            eps_surf = self.font_small.render(eps_text, True, COLOR_NEON_YELLOW)
            self.screen.blit(eps_surf, (WINDOW_WIDTH - 300, 38))

    def _draw_hud(self, env, agent, mode, extra_info):
        """Draw the right-side HUD panel."""
        panel_x = ARENA_OFFSET_X + GRID_SIZE * CELL_SIZE + 25
        panel_y = ARENA_OFFSET_Y
        panel_w = WINDOW_WIDTH - panel_x - 20
        panel_h = GRID_SIZE * CELL_SIZE

        # Panel background
        panel_rect = pygame.Rect(panel_x - 5, panel_y - 5, panel_w + 10, panel_h + 10)
        pygame.draw.rect(self.screen, COLOR_BG_PANEL, panel_rect)
        self._draw_neon_rect(self.screen, COLOR_PANEL_BORDER, panel_rect, 1, 2)

        info = env.get_display_info()
        y = panel_y + 5

        # === AGENT STATUS ===
        self._draw_section_header("AGENT STATUS", panel_x, y)
        y += 25

        # HP bar (large)
        hp_ratio = info['agent_hp'] / info['agent_max_hp']
        hp_color = COLOR_NEON_GREEN if hp_ratio > 0.5 else (COLOR_NEON_YELLOW if hp_ratio > 0.25 else COLOR_NEON_RED)
        bar_w = panel_w - 10
        pygame.draw.rect(self.screen, COLOR_HEALTH_BAR_BG, (panel_x, y, bar_w, 16))
        pygame.draw.rect(self.screen, hp_color, (panel_x, y, int(bar_w * hp_ratio), 16))
        pygame.draw.rect(self.screen, hp_color, (panel_x, y, bar_w, 16), 1)
        hp_text = self.font_small.render(f"HP: {info['agent_hp']}/{info['agent_max_hp']}", True, (255, 255, 255))
        self.screen.blit(hp_text, (panel_x + 4, y + 1))
        y += 25

        self._draw_info_line("Position", f"({info['agent_pos'][0]}, {info['agent_pos'][1]})", panel_x, y)
        y += 18
        self._draw_info_line("Health", info['health_bin'].upper(), panel_x, y, hp_color)
        y += 18
        self._draw_info_line("Kills", str(info['kills']), panel_x, y, COLOR_NEON_MAGENTA)
        y += 28

        # === CURRENT STATE ===
        self._draw_section_header("STATE VECTOR", panel_x, y)
        y += 25

        self._draw_info_line("Near Wall", info['near_wall'], panel_x, y, COLOR_NEON_ORANGE)
        y += 18
        self._draw_info_line("Enemy Dir", info['nearest_enemy_dir'], panel_x, y, COLOR_NEON_RED)
        y += 18
        self._draw_info_line("Enemy Dist", info['nearest_enemy_dist'], panel_x, y, COLOR_NEON_RED)
        y += 18
        # Enemy type with type-specific color
        etype = info.get('nearest_enemy_type', 'none')
        etype_colors = {
            'drone': COLOR_ENEMY_DRONE,
            'sentinel': COLOR_ENEMY_SENTINEL,
            'phantom': COLOR_ENEMY_PHANTOM,
        }
        etype_color = etype_colors.get(etype, COLOR_TEXT_DIM)
        self._draw_info_line("Enemy Type", etype.upper(), panel_x, y, etype_color)
        y += 18
        self._draw_info_line("HP Pack Dir", info['nearest_hp_dir'], panel_x, y, COLOR_NEON_GREEN)
        y += 18
        self._draw_info_line("Enemies", str(info['enemies_alive']), panel_x, y)
        y += 28

        # === ACTION & REWARD ===
        self._draw_section_header("ACTION / REWARD", panel_x, y)
        y += 25

        action_color = COLOR_NEON_MAGENTA if 'ATTACK' in info['action'] else COLOR_NEON_CYAN
        self._draw_info_line("Action", info['action'], panel_x, y, action_color)
        y += 18

        r = info['reward']
        r_color = COLOR_NEON_GREEN if r > 0 else (COLOR_NEON_RED if r < 0 else COLOR_TEXT_DIM)
        self._draw_info_line("Reward", f"{r:+.2f}", panel_x, y, r_color)
        y += 18

        tr = info['total_reward']
        tr_color = COLOR_NEON_GREEN if tr > 0 else (COLOR_NEON_RED if tr < 0 else COLOR_TEXT_DIM)
        self._draw_info_line("Total R", f"{tr:.1f}", panel_x, y, tr_color)
        y += 18

        self._draw_info_line("Step", f"{info['step']}/{MAX_STEPS_PER_EPISODE}", panel_x, y)
        y += 28

        # === Q-VALUES (if agent provided) ===
        if agent is not None:
            self._draw_section_header("Q-VALUES", panel_x, y)
            y += 22

            state = info['state']
            q_vals = agent.get_q_values(state)
            max_q = max(q_vals) if q_vals else 0

            for i, (action_name) in enumerate(ACTIONS.values()):
                q = q_vals[i]
                is_best = (q == max_q and q != 0)
                color = COLOR_NEON_YELLOW if is_best else COLOR_TEXT_DIM
                short_name = action_name[:8].ljust(8)
                text = f"{short_name} {q:+.2f}"
                surf = self.font_tiny.render(text, True, color)
                self.screen.blit(surf, (panel_x + 2, y))
                y += 14

        # === CONTROLS ===
        y = panel_y + panel_h - 70
        pygame.draw.line(self.screen, COLOR_PANEL_BORDER,
                         (panel_x, y), (panel_x + panel_w, y))
        y += 8
        if mode == 'human':
            controls = [
                "Arrow/WASD: Move  SPACE: Attack",
                "[R] Reset  [P] Watch AI  [ESC] Quit",
                "[T] Train  [S] Save  [G] Plot",
            ]
        else:
            controls = [
                "[T] Train  [P] Watch AI  [H] Play",
                "[S] Save   [L] Load  [ESC] Quit",
                "[R] Reset  [+/-] Speed  [G] Plot",
            ]
        for line in controls:
            surf = self.font_tiny.render(line, True, COLOR_TEXT_DIM)
            self.screen.blit(surf, (panel_x + 2, y))
            y += 14

    def _draw_section_header(self, text, x, y):
        """Draw a neon section header."""
        surf = self.font_small.render(f"[ {text} ]", True, COLOR_NEON_CYAN)
        self.screen.blit(surf, (x, y))
        line_y = y + 16
        pygame.draw.line(self.screen, (*COLOR_NEON_CYAN[:3],), (x, line_y), (x + 200, line_y))

    def _draw_info_line(self, label, value, x, y, value_color=None):
        """Draw a label: value info line."""
        label_surf = self.font_small.render(f"{label}:", True, COLOR_TEXT_DIM)
        self.screen.blit(label_surf, (x + 2, y))
        val_color = value_color or COLOR_TEXT_PRIMARY
        val_surf = self.font_small.render(str(value), True, val_color)
        self.screen.blit(val_surf, (x + 110, y))

    def draw_game_over(self, env):
        """Draw game over overlay."""
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, 0))

        # Distinguish survived vs died
        survived = env.agent.alive
        if survived:
            title_text = "MISSION COMPLETE"
            title_color = COLOR_NEON_GREEN
        else:
            title_text = "SYSTEM FAILURE"
            title_color = COLOR_NEON_RED

        text = self.font_large.render(title_text, True, title_color)
        rect = text.get_rect(center=(ARENA_OFFSET_X + GRID_SIZE * CELL_SIZE // 2,
                                      WINDOW_HEIGHT // 2 - 30))
        self.screen.blit(text, rect)

        info = env.get_display_info()
        stats = f"Kills: {info['kills']}  |  Steps: {info['step']}  |  Score: {info['total_reward']:.1f}"
        stats_surf = self.font_medium.render(stats, True, COLOR_TEXT_PRIMARY)
        stats_rect = stats_surf.get_rect(center=(rect.centerx, rect.centery + 40))
        self.screen.blit(stats_surf, stats_rect)

        restart = self.font_small.render("[R] Restart  |  [H] Human Play  |  [P] Watch AI  |  [ESC] Quit", True, COLOR_TEXT_DIM)
        restart_rect = restart.get_rect(center=(rect.centerx, rect.centery + 75))
        self.screen.blit(restart, restart_rect)

    def draw_training_progress(self, episode, total_episodes, avg_reward, avg_kills, epsilon):
        """Draw training progress overlay at bottom."""
        bar_y = WINDOW_HEIGHT - 35
        progress = episode / total_episodes

        # Background
        pygame.draw.rect(self.screen, COLOR_BG_PANEL, (0, bar_y - 5, WINDOW_WIDTH, 40))
        pygame.draw.line(self.screen, COLOR_NEON_MAGENTA, (0, bar_y - 5), (WINDOW_WIDTH, bar_y - 5))

        # Progress bar
        bar_w = 300
        bar_x = 20
        pygame.draw.rect(self.screen, COLOR_GRID_LINE, (bar_x, bar_y + 3, bar_w, 14))
        pygame.draw.rect(self.screen, COLOR_NEON_MAGENTA, (bar_x, bar_y + 3, int(bar_w * progress), 14))
        pygame.draw.rect(self.screen, COLOR_NEON_MAGENTA, (bar_x, bar_y + 3, bar_w, 14), 1)

        # Stats text
        pct = int(progress * 100)
        text = f"Training: {episode}/{total_episodes} ({pct}%)  |  Avg R: {avg_reward:.1f}  |  Avg K: {avg_kills:.1f}  |  eps: {epsilon:.4f}"
        surf = self.font_small.render(text, True, COLOR_TEXT_PRIMARY)
        self.screen.blit(surf, (bar_x + bar_w + 15, bar_y + 3))
