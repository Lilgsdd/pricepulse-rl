import numpy as np
from src.env import DynamicPricingEnv


class QLearningPricingAgent:
    """
    Agen Reinforcement Learning berbasis Tabular Q-Learning.
    Cepat dilatih (real-time di dashboard) dan sangat explainable
    karena Q-Table bisa langsung dipetakan menjadi Policy Heatmap.
    """

    def __init__(
        self,
        num_day_bins: int,
        num_stock_bins: int,
        num_actions: int,
        lr: float = 0.15,
        gamma: float = 0.98,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.992,
    ):
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.num_actions = num_actions

        self.q_table = np.zeros((num_day_bins, num_stock_bins, num_actions))

    def select_action(self, state, greedy: bool = False) -> int:
        day_bin, stock_bin = state
        if (not greedy) and (np.random.rand() < self.epsilon):
            return int(np.random.randint(self.num_actions))
        return int(np.argmax(self.q_table[day_bin, stock_bin]))

    def update(self, state, action: int, reward: float, next_state, done: bool):
        d, s = state
        nd, ns = next_state
        target = reward if done else reward + self.gamma * np.max(self.q_table[nd, ns])
        self.q_table[d, s, action] += self.lr * (target - self.q_table[d, s, action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_rl_agent(env_params: dict, episodes: int = 800, seed: int = 42):
    """Melatih agen Q-Learning pada parameter pasar yang dipilih owner bisnis."""
    np.random.seed(seed)
    env = DynamicPricingEnv(**env_params, seed=seed)
    agent = QLearningPricingAgent(
        num_day_bins=env.num_day_bins,
        num_stock_bins=env.num_stock_bins,
        num_actions=env.action_space.n,
    )

    rewards_history = []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        done = False
        while not done:
            action = agent.select_action(state, greedy=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
        agent.decay_epsilon()
        rewards_history.append(total_reward)

    return agent, rewards_history


if __name__ == "__main__":
    params = dict(cogs=50.0, base_price=100.0, initial_stock=100, horizon_days=30, base_demand=4.0, elasticity=2.0)
    agent, hist = train_rl_agent(params, episodes=600)
    print(f"Training selesai! Rata-rata profit 50 episode awal: ${np.mean(hist[:50]):,.2f}")
    print(f"Rata-rata profit 50 episode akhir: ${np.mean(hist[-50:]):,.2f}")
