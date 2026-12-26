import gymnasium as gym
from gymnasium import spaces
import numpy as np


class DynamicPricingEnv(gym.Env):
    """
    Custom Gymnasium Environment untuk Dynamic Pricing & Inventory Optimization.
    Mendukung biaya simpan gudang (holding_cost) dan nilai sisa (salvage_value).
    """

    def __init__(
        self,
        cogs: float = 50.0,
        base_price: float = 100.0,
        initial_stock: int = 100,
        horizon_days: int = 30,
        base_demand: float = 4.0,
        elasticity: float = 2.0,
        holding_cost: float = 0.25,
        salvage_value: float = 20.0,
        scenario: str = "normal",
        seed: int = 42,
    ):
        super().__init__()
        self.cogs = cogs
        self.base_price = base_price
        self.initial_stock = initial_stock
        self.horizon_days = horizon_days
        self.base_demand = base_demand
        self.elasticity = elasticity
        self.holding_cost = holding_cost
        self.salvage_value = salvage_value
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)

        # 5 pilihan pengali harga: -20%, -10%, Normal, +10%, +20%
        self.price_multipliers = np.array([0.80, 0.90, 1.00, 1.10, 1.20])
        self.action_labels = ["-20%", "-10%", "Normal (0%)", "+10%", "+20%"]
        self.action_space = spaces.Discrete(len(self.price_multipliers))

        # State diskrit: (day_bin, stock_bin) -> 6 x 11 untuk Policy Heatmap yang bersih
        self.num_day_bins = 6
        self.num_stock_bins = 11
        self.observation_space = spaces.MultiDiscrete([self.num_day_bins, self.num_stock_bins])

        self.reset()

    def get_state_for(self, day_left: int, stock: int):
        """Helper publik untuk kalkulator rekomendasi harga hari ini."""
        day_ratio = np.clip(day_left / max(1, self.horizon_days), 0.0, 1.0)
        stock_ratio = np.clip(stock / max(1, self.initial_stock), 0.0, 1.0)

        day_bin = int(np.clip(np.floor(day_ratio * (self.num_day_bins - 1)), 0, self.num_day_bins - 1))
        stock_bin = int(np.clip(np.floor(stock_ratio * (self.num_stock_bins - 1)), 0, self.num_stock_bins - 1))
        return (day_bin, stock_bin)

    def _get_state(self):
        return self.get_state_for(self.day_left, self.stock)

    def _compute_expected_demand(self, price_mult: float) -> float:
        demand_factor = 1.0
        effective_mult = price_mult

        if self.scenario == "demand_spike":
            demand_factor = 1.45
        elif self.scenario == "slump":
            demand_factor = 0.60
        elif self.scenario == "price_war":
            effective_mult = price_mult / 0.85

        expected = self.base_demand * demand_factor * np.exp(-self.elasticity * (effective_mult - 1.0))
        return max(0.1, expected)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.day_left = self.horizon_days
        self.stock = self.initial_stock
        self.total_profit = 0.0
        self.total_revenue = 0.0
        self.total_holding_cost = 0.0
        self.salvage_adjustment = 0.0
        return self._get_state(), {}

    def step(self, action: int):
        price_mult = self.price_multipliers[action]
        price = self.base_price * price_mult

        expected_demand = self._compute_expected_demand(price_mult)
        demand = int(self.rng.poisson(expected_demand))
        sold = min(self.stock, demand)

        revenue = sold * price
        sales_profit = sold * (price - self.cogs)

        self.stock -= sold
        self.day_left -= 1

        # Biaya simpan gudang untuk stok yang tersisa hari ini
        daily_holding = self.stock * self.holding_cost
        reward = sales_profit - daily_holding
        self.total_holding_cost += daily_holding
        self.total_revenue += revenue

        terminated = (self.day_left <= 0) or (self.stock <= 0)

        # Jika waktu habis dan masih ada stok sisa: hitung salvage value vs COGS
        salvage_delta = 0.0
        if self.day_left <= 0 and self.stock > 0:
            salvage_delta = self.stock * (self.salvage_value - self.cogs)
            reward += salvage_delta
            self.salvage_adjustment = salvage_delta

        self.total_profit += reward

        info = {
            "price": round(price, 2),
            "price_mult": price_mult,
            "demand": demand,
            "sold": sold,
            "revenue": round(revenue, 2),
            "holding_cost": round(daily_holding, 2),
            "salvage_delta": round(salvage_delta, 2),
            "profit": round(reward, 2),
            "stock_left": self.stock,
            "day_left": self.day_left,
        }
        return self._get_state(), float(reward), terminated, False, info
