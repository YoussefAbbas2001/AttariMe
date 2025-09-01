import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import matplotlib.pyplot as plt


class BanditWalkEnv(gym.Env):
    """
    Bandit Walk (1D random walk) with Pygame rendering.
    - States: positions [0 ... n-1]
    - Start: middle
    - Actions: 0=left, 1=right
    - Terminal: left=bad (reward=0), right=good (reward=1)
    """

    metadata = {"render_modes": ["ansi", "human"], "render_fps": 4}

    def __init__(self, n_states=7, cell_size=80):
        super().__init__()

        self.n_states = n_states
        self.start_state = n_states // 2
        self.state = self.start_state

        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(n_states)

        # Pygame rendering
        self.cell_size = cell_size
        self.window_size = (self.n_states * self.cell_size, self.cell_size)
        self.screen = None
        self.clock = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.start_state
        return self.state, {}

    def step(self, action):
        if action == 0:
            self.state -= 1
        elif action == 1:
            self.state += 1

        terminated = False
        reward = 0.0

        if self.state == 0:  # left terminal
            terminated = True
            reward = 0.0
        elif self.state == self.n_states - 1:  # right terminal
            terminated = True
            reward = 1.0

        return self.state, reward, terminated, False, {}

    def render(self, mode="human"):
        if mode == "ansi":
            line = ["□"] * self.n_states
            line[self.state] = "🤖"
            line[0] = "🏴"
            line[-1] = "🏆"
            return "".join(line)

        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode(self.window_size)
            pygame.display.set_caption("Bandit Walk")
            self.clock = pygame.time.Clock()

        self.screen.fill((0, 0, 0))  # black background

        for i in range(self.n_states):
            rect = pygame.Rect(i * self.cell_size, 0, self.cell_size, self.cell_size)

            if i == 0:
                color = (200, 50, 50)  # red terminal (bad)
            elif i == self.n_states - 1:
                color = (50, 200, 50)  # green terminal (good)
            elif i == self.state:
                color = (50, 50, 200)  # agent
            else:
                color = (255, 255, 255)  # normal state

            pygame.draw.rect(self.screen, color, rect)
            pygame.draw.rect(self.screen, (0, 0, 0), rect, 2)  # border

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None


env = BanditWalkEnv(n_states=7)

obs, info = env.reset()
done = False

# while not done:
#     action = env.action_space.sample()
#     obs, reward, done, truncated, info = env.step(action)
#     # env.render(mode="human")  # shows pygame window
#     render = env.render(mode="ansi")  # shows pygame window
#     print(f"{render:^12} | Action : {action}, Reward : {reward}")

# env.close()


env = BanditWalkEnv(n_states=7)
n_states = env.n_states
V = np.zeros(n_states)
alpha = 0.9       # Learning rate
gamma = 1.0       # not discounter
n_episodes = 500

plt.ion()
fig, ax = plt.subplots()
bars = ax.bar(range(n_states), V)
ax.set_ylim(0, 1)
ax.set_xlabel("State")
ax.set_ylabel("Value (V)")
ax.set_title("TD(0) State Values")

# Create a text object in the first quarter
info_text = ax.text((n_states // 2) - 0.5, 0.8, "", fontsize=12, color="purple")

for episode in range(n_episodes):
    state, _ = env.reset()
    done = False
    while not done:
        action = env.action_space.sample()
        next_state, reward, done, truncated, info = env.step(action)
        V[state] = V[state] + alpha * (reward + gamma * V[next_state] - V[state])
        state = next_state

        # Update episode texts
        info_text.set_text(f"Episode: {episode+1}")

        # Update bar plot
        for i, b in enumerate(bars):
            b.set_height(V[i])
        plt.pause(0.01)

plt.ioff()
plt.show()

print("TD(0) State Values:")
for s in range(n_states):
    print(f"V({s}) = {V[s]:.3f}")

env.close()
