import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
import sys
from constants import MAX_STEPS
try:
    from numba import jit
    __numba = True
except ImportError:
    __numba = False

class Constants:
    # platform constants
    PLATFORM_HEIGHT = 40.0
    WIDTH1 = 250
    WIDTH2 = 275
    WIDTH3 = 50
    GAP1 = 225
    GAP2 = 235
    HEIGHT1 = 0.0
    HEIGHT2 = 0.0
    HEIGHT3 = 0.0
    MAX_HEIGHT = max(1.0, HEIGHT1, HEIGHT2, HEIGHT3)
    MAX_PLATFORM_WIDTH = max(WIDTH1, WIDTH2, WIDTH3)
    TOTAL_WIDTH = WIDTH1 + WIDTH2 + WIDTH3 + GAP1 + GAP2
    MAX_GAP = max(GAP1, GAP2)
    CHECK_SCALE = True

    # enemy constants
    ENEMY_SPEED = 30.0
    ENEMY_NOISE = 0.5
    ENEMY_SIZE = np.array((20.0, 30.0))

    # player constants
    PLAYER_NOISE = ENEMY_NOISE
    PLAYER_SIZE = np.copy(ENEMY_SIZE)

    # action constants
    DT = 0.05
    MAX_DX = 100.0
    MAX_DY = 200.0
    MAX_DX_ON = 70.0
    MAX_DDX = (MAX_DX - MAX_DX_ON) / DT
    MAX_DDY = MAX_DY / DT
    LEAP_DEV = 1.0
    HOP_DEV = 1.0
    VELOCITY_DECAY = 0.99
    GRAVITY = 9.8

    # scaling constants
    SHIFT_VECTOR = np.array([PLAYER_SIZE[0], 0., 0., ENEMY_SPEED, 0., 0., 0., 0., 0.])
    SCALE_VECTOR = np.array([TOTAL_WIDTH + PLAYER_SIZE[0], MAX_DX, TOTAL_WIDTH, 2 * ENEMY_SPEED,
                             MAX_PLATFORM_WIDTH, MAX_PLATFORM_WIDTH, MAX_GAP, TOTAL_WIDTH, MAX_HEIGHT])

    # action parameters
    PARAMETERS_MIN = np.array([0, 0, 0])
    PARAMETERS_MAX = np.array([30, 720, 430])

RUN = "run"
HOP = "hop"
LEAP = "leap"
JUMP = "jump"

ACTION_LOOKUP = {0: RUN, 1: HOP, 2: LEAP}

SCREEN_HEIGHT = 300
SCREEN_WIDTH = int(Constants.TOTAL_WIDTH)

class CustomPlatformEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.xpos = 0.0
        self.player = Player()
        self.platform1 = Platform(0.0, Constants.HEIGHT1, Constants.WIDTH1)
        self.platform2 = Platform(Constants.GAP1 + self.platform1.size[0], Constants.HEIGHT2, Constants.WIDTH2)
        self.platform3 = Platform(self.platform2.position[0] + Constants.GAP2 + self.platform2.size[0], Constants.HEIGHT3, Constants.WIDTH3)
        self.enemy1 = Enemy(self.platform1)
        self.enemy2 = Enemy(self.platform2)
        self.rng = None
        self.window = None
        self.clock = None
        self.draw_surface = None
        self.centre = np.array((0, 100)) / 2
        self.render_states = []

        self.action_space = spaces.Tuple((
            spaces.Discrete(3),
            spaces.Tuple((
                spaces.Box(low=np.array([Constants.PARAMETERS_MIN[0]]), high=np.array([Constants.PARAMETERS_MAX[0]]), dtype=np.float32),
                spaces.Box(low=np.array([Constants.PARAMETERS_MIN[1]]), high=np.array([Constants.PARAMETERS_MAX[1]]), dtype=np.float32),
                spaces.Box(low=np.array([Constants.PARAMETERS_MIN[2]]), high=np.array([Constants.PARAMETERS_MAX[2]]), dtype=np.float32)
            ))
        ))
        self.observation_space = spaces.Tuple((
            spaces.Box(low=0.0, high=1.0, shape=(9,), dtype=np.float32),
            spaces.Discrete(MAX_STEPS)
        ))

    def seed(self, seed=None):
        self.rng, seed = gym.utils.seeding.np_random(seed)
        self.player.np_random = self.rng
        self.enemy1.np_random = self.rng
        self.enemy2.np_random = self.rng
        return [seed]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.xpos = 0.0
        self.player.reset()
        self.enemy1.reset()
        self.enemy2.reset()
        self.render_states = []
        state = self.get_state()
        if self.render_mode == 'human':
            self.render()
        return (state, 0), {}

    def step(self, action):
        act_index = action[0]
        act = ACTION_LOOKUP[act_index]
        param = action[1][act_index][0]
        param = np.clip(param, Constants.PARAMETERS_MIN[act_index], Constants.PARAMETERS_MAX[act_index])

        terminal = False
        truncated = False
        running = True
        steps = 0
        difft = 1.0
        reward = 0.0
        self.xpos = self.player.position[0]

        while running:
            reward, terminal = self._update(act, param)
            if act == RUN:
                difft -= Constants.DT
                running = difft > 0
            elif act in [HOP, LEAP]:
                running = not self._on_platforms()
            if terminal or steps >= MAX_STEPS:
                running = False
            steps += 1
            if steps >= MAX_STEPS:
                truncated = True

        state = self.get_state()
        obs = (state, steps)
        if self.render_mode == 'human':
            self.render()
        return obs, reward, terminal, truncated, {}

    def render(self):
        if self.render_mode is None:
            return
        self._initialise_window()
        self._draw_render_states()
        if self.render_mode == 'rgb_array':
            return self._get_image()
        elif self.render_mode == 'human':
            self._draw_to_screen()

    def close(self):
        if self.window is None:
            pygame.display.quit()
            pygame.quit()
            self.window = None

    def _initialise_window(self):
        if self.window is None:
            pygame.init()
            self.window_size = (SCREEN_WIDTH, SCREEN_HEIGHT)
            self.window = pygame.display.set_mode(self.window_size)
            self.clock = pygame.time.Clock()
            self.draw_surface = pygame.Surface(self.window_size)
            # Define colors
            self.background_color = (135, 206, 235)  # Sky blue
            self.platform_color = (139, 69, 19)      # Brown
            self.player_color = (0, 128, 0)          # Green
            self.enemy_color = (255, 0, 0)           # Red

    def _draw_entity(self, entity, color):
        pos = entity.position + self.centre
        size = entity.size
        rect = pygame.Rect(pos[0], pos[1], size[0], size[1])
        pygame.draw.rect(self.draw_surface, color, rect)

    def _draw_background(self):
        self.draw_surface.fill(self.background_color)
        self._draw_entity(self.platform1, self.platform_color)
        self._draw_entity(self.platform2, self.platform_color)
        self._draw_entity(self.platform3, self.platform_color)

    def _draw_foreground(self, render_state=None):
        if render_state:
            player_pos, enemy1_pos, enemy2_pos = render_state
        else:
            player_pos = self.player.position
            enemy1_pos = self.enemy1.position
            enemy2_pos = self.enemy2.position
        self._draw_entity(Player(position=player_pos, size=Constants.PLAYER_SIZE), self.player_color)
        self._draw_entity(Enemy(self.platform1, position=enemy1_pos, size=Constants.ENEMY_SIZE), self.enemy_color)
        self._draw_entity(Enemy(self.platform2, position=enemy2_pos, size=Constants.ENEMY_SIZE), self.enemy_color)

    def _get_image(self, alpha=255):
        surf = pygame.transform.flip(self.draw_surface, False, True)
        surf.set_alpha(alpha)
        image_data = pygame.surfarray.array3d(pygame.transform.rotate(surf, 90))
        return image_data

    def _draw_render_state(self, render_state):
        self._draw_background()
        self._draw_foreground(render_state)
        if self.render_mode == 'human':
            self._draw_to_screen()

    def _draw_render_states(self):
        for render_state in self.render_states:
            self._draw_render_state(render_state)
        self.render_states = []

    def _draw_to_screen(self, alpha=255):
        surf = pygame.transform.flip(self.draw_surface, False, True)
        surf.set_alpha(alpha)
        self.window.blit(surf, (0, 0))
        pygame.display.update()

    def _on_platforms(self):
        for platform in [self.platform1, self.platform2, self.platform3]:
            if self.player.on_platform(platform):
                return True
        return False

    def _perform_action(self, act, parameters, dt=Constants.DT):
        if self._on_platforms():
            if act == JUMP:
                self.player.jump(parameters)
            elif act == RUN:
                self.player.run(parameters, dt)
            elif act == LEAP:
                self.player.leap_to(parameters)
            elif act == HOP:
                self.player.hop_to(parameters)
        else:
            self.player.fall()

    def _lower_bound(self):
        return min(self.platform1.position[1], self.platform2.position[1], self.platform3.position[1])

    def _right_bound(self):
        return self.platform3.position[0] + self.platform3.size[0]

    def _terminal_check(self, reward=0.0):
        end_episode = self.player.position[1] < self._lower_bound() + Constants.PLATFORM_HEIGHT
        right = self.player.position[0] >= self._right_bound()
        for entity in [self.enemy1, self.enemy2]:
            if self.player.colliding(entity):
                end_episode = True
        if right:
            reward = (self._right_bound() - self.xpos) / self._right_bound()
            end_episode = True
        return reward, end_episode

    def _update(self, act, param, dt=Constants.DT):
        self.render_states.append([self.player.position.copy(), self.enemy1.position.copy(), self.enemy2.position.copy()])
        self._perform_action(act, param, dt)
        if self._on_platforms():
            self.player.ground_bound()
        if self.player.position[0] > self.platform2.position[0]:
            enemy = self.enemy2
        else:
            enemy = self.enemy1
        for entity in [self.player, enemy]:
            entity.update(dt)
        for platform in [self.platform1, self.platform2, self.platform3]:
            if self.player.colliding(platform):
                self.player.decollide(platform)
                self.player.velocity[0] = 0.0
        reward = (self.player.position[0] - self.xpos) / self._right_bound()
        return self._terminal_check(reward)

    def _platform_features(self, basic_features):
        xpos = basic_features[0]
        if xpos < Constants.WIDTH1 + Constants.GAP1:
            pos = 0.0
            wd1 = Constants.WIDTH1
            wd2 = Constants.WIDTH2
            gap = Constants.GAP1
            diff = Constants.HEIGHT2 - Constants.HEIGHT1
        elif xpos < Constants.WIDTH1 + Constants.GAP1 + Constants.WIDTH2 + Constants.GAP2:
            pos = Constants.WIDTH1 + Constants.GAP1
            wd1 = Constants.WIDTH2
            wd2 = Constants.WIDTH3
            gap = Constants.GAP2
            diff = Constants.HEIGHT3 - Constants.HEIGHT2
        else:
            pos = Constants.WIDTH1 + Constants.GAP1 + Constants.WIDTH2 + Constants.GAP2
            wd1 = Constants.WIDTH3
            wd2 = 0.0
            gap = 0.0
            diff = 0.0
        return [wd1, wd2, gap, pos, diff]

    def _scale_state(self, state):
        scaled = (state + Constants.SHIFT_VECTOR) / Constants.SCALE_VECTOR
        return scaled

    def get_state(self):
        if self.player.position[0] > self.platform2.position[0]:
            enemy = self.enemy2
        else:
            enemy = self.enemy1
        basic_features = [
            self.player.position[0],
            self.player.velocity[0],
            enemy.position[0],
            enemy.dx
        ]
        platform_features = self._platform_features(basic_features)
        state = np.concatenate((basic_features, platform_features))
        scaled_state = self._scale_state(state)
        return scaled_state.astype(np.float32)

class Platform:
    def __init__(self, xpos, ypos, width):
        self.position = np.array((xpos, ypos))
        self.size = np.array((width, Constants.PLATFORM_HEIGHT))

class Enemy:
    size = Constants.ENEMY_SIZE
    speed = Constants.ENEMY_SPEED

    def __init__(self, platform, position=None, size=None):
        self.dx = -self.speed
        self.platform = platform
        if position is None:
            self.position = self.platform.size + self.platform.position
            self.position[0] -= self.size[0]
        else:
            self.position = np.array(position)
        self.np_random = np.random
        self.size = Constants.ENEMY_SIZE if size is None else np.array(size)

    def reset(self):
        self.dx = -self.speed
        self.position = self.platform.size + self.platform.position
        self.position[0] -= self.size[0]

    def update(self, dt):
        right = self.platform.position[0] + self.platform.size[0] - self.size[0]
        if not self.platform.position[0] < self.position[0] < right:
            self.dx *= -1
        self.dx += self.np_random.normal(0.0, Constants.ENEMY_NOISE * dt)
        self.dx = np.clip(self.dx, -self.speed, self.speed)
        self.position[0] += self.dx * dt
        self.position[0] = np.clip(self.position[0], self.platform.position[0], right)

class Player:
    size = Constants.ENEMY_SIZE
    speed = Constants.ENEMY_SPEED

    def __init__(self, position=None, size=None):
        if position is None:
            self.position = np.array((0., Constants.PLATFORM_HEIGHT))
        else:
            self.position = np.array(position)
        self.velocity = np.array((0., 0.0))
        self.np_random = np.random
        self.size = Constants.PLAYER_SIZE if size is None else np.array(size)

    def reset(self):
        self.position = np.array((0., Constants.PLATFORM_HEIGHT))
        self.velocity = np.array((0., 0.0))

    def update(self, dt):
        self.position += self.velocity * dt
        self.position[0] = np.clip(self.position[0], 0.0, Constants.TOTAL_WIDTH)
        self.velocity[0] *= Constants.VELOCITY_DECAY

    def accelerate(self, accel, dt=Constants.DT):
        accel = np.clip(accel, (-Constants.MAX_DDX, -Constants.MAX_DDY), (Constants.MAX_DDX, Constants.MAX_DDY))
        self.velocity += accel * dt
        self.velocity[0] -= abs(self.np_random.normal(0.0, Constants.PLAYER_NOISE * dt))
        self.velocity = np.clip(self.velocity, (-Constants.MAX_DX, -Constants.MAX_DY), (Constants.MAX_DX, Constants.MAX_DY))
        self.velocity[0] = max(self.velocity[0], 0.0)

    def ground_bound(self):
        self.velocity[0] = np.clip(self.velocity[0], 0.0, Constants.MAX_DX_ON)

    def run(self, power, dt):
        if dt > 0:
            self.accelerate(np.array((power / dt, 0.0)), dt)

    def jump(self, power):
        self.accelerate(np.array((0.0, power / Constants.DT)))

    def jump_to(self, diffx, dy0, dev):
        time = 2.0 * dy0 / Constants.GRAVITY + 1.0
        dx0 = diffx / time - self.velocity[0]
        dx0 = np.clip(dx0, -Constants.MAX_DDX, Constants.MAX_DY - dy0)
        if dev > 0:
            noise = -abs(self.np_random.normal(0.0, dev, 2))
        else:
            noise = np.zeros((2,))
        acceleration = np.array((dx0, dy0)) + noise
        self.accelerate(acceleration / Constants.DT)

    def hop_to(self, diffx):
        self.jump_to(diffx, 35.0, Constants.HOP_DEV)

    def leap_to(self, diffx):
        self.jump_to(diffx, 25.0, Constants.LEAP_DEV)

    def fall(self):
        self.accelerate(np.array((0.0, -Constants.GRAVITY)))

    def decollide(self, other):
        precorner = other.position - self.size
        postcorner = other.position + other.size
        newx, newy = self.position[0], self.position[1]
        if self.position[0] < other.position[0]:
            newx = precorner[0]
        elif self.position[0] > postcorner[0] - self.size[0]:
            newx = postcorner[0]
        if self.position[1] < other.position[1]:
            newy = precorner[1]
        elif self.position[1] > postcorner[1] - self.size[1]:
            newy = postcorner[1]
        if newx == self.position[0]:
            self.velocity[1] = 0.0
            self.position[1] = newy
        elif newy == self.position[1]:
            self.velocity[0] = 0.0
            self.position[0] = newx
        elif abs(self.position[0] - newx) < abs(self.position[1] - newy):
            self.velocity[0] = 0.0
            self.position[0] = newx
        else:
            self.velocity[1] = 0.0
            self.position[1] = newy

    def above_platform(self, platform):
        return -self.size[0] <= self.position[0] - platform.position[0] <= platform.size[0]

    def on_platform(self, platform):
        ony = self.position[1] - platform.position[1] == platform.size[1]
        return self.above_platform(platform) and ony

    def colliding(self, other):
        return _colliding(self.size, self.position, other.size, other.position)

if __numba:
    @jit(nogil=True, nopython=True)
    def _colliding(self_size, self_position, other_size, other_position):
        precorner = other_position - self_size
        postcorner = other_position + other_size
        collide = np.all(precorner < self_position)
        collide = collide and np.all(self_position < postcorner)
        return collide
else:
    def _colliding(self_size, self_position, other_size, other_position):
        precorner = other_position - self_size
        postcorner = other_position + other_size
        collide = np.all(precorner < self_position)
        collide = collide and np.all(self_position < postcorner)
        return collide