import numpy as np
import pandas as pd
from src.env import DynamicPricingEnv


def fixed_price_policy(state, env) -> int:
    return 2


def rule_based_clearance_policy(state, env) -> int:
    day_ratio = env.day_left / max(1, env.horizon_days)
    stock_ratio = env.stock / max(1, env.initial_stock)

    if day_ratio < 0.25 and stock_ratio > 0.30:
        return 0  # -20%
    if day_ratio < 0.50 and stock_ratio > 0.50:
        return 1  # -10%
    if stock_ratio < 0.20 and day_ratio > 0.50:
        return 3  # +10%
    return 2      # Normal


def random_policy(state, env) -> int:
    return int(env.rng.integers(0, env.action_space.n))


def simulate_policy(env_params: dict, policy_fn, seed: int = 999) -> tuple[dict, pd.DataFrame]:
    env = DynamicPricingEnv(**env_params, seed=seed)
    state, _ = env.reset(seed=seed)

    records = []
    day_idx = 1
    done = False
    while not done:
        action = policy_fn(state, env)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        records.append({
            "day": day_idx,
            "action_label": env.action_labels[action],
            "price": info["price"],
            "demand": info["demand"],
            "sold": info["sold"],
            "revenue": info["revenue"],
            "holding_cost": info["holding_cost"],
            "profit": info["profit"],
            "stock_left": info["stock_left"],
        })
        state = next_state
        day_idx += 1

    history_df = pd.DataFrame(records)
    summary = {
        "total_profit": round(float(env.total_profit), 2),
        "total_revenue": round(float(env.total_revenue), 2),
        "holding_cost": round(float(env.total_holding_cost), 2),
        "salvage_pnl": round(float(env.salvage_adjustment), 2),
        "units_sold": int(env.initial_stock - env.stock),
        "stock_left": int(env.stock),
        "sell_through_pct": round(((env.initial_stock - env.stock) / max(1, env.initial_stock)) * 100, 1),
    }
    return summary, history_df


def run_head_to_head(env_params: dict, agent, eval_seed: int = 999):
    rl_policy = lambda state, env: agent.select_action(state, greedy=True)

    strategies = {
        "RL Agent (Q-Learning)": rl_policy,
        "Rule-Based Clearance": rule_based_clearance_policy,
        "Fixed Price (Normal)": fixed_price_policy,
        "Random Pricing": random_policy,
    }

    results = {}
    histories = {}
    for name, fn in strategies.items():
        summary, df = simulate_policy(env_params, fn, seed=eval_seed)
        results[name] = summary
        histories[name] = df

    return results, histories


def run_monte_carlo_evaluation(env_params: dict, agent, num_trials: int = 50, base_seed: int = 1000) -> pd.DataFrame:
    """
    Menguji semua strategi di banyak skenario acak sekaligus untuk mengukur
    ketangguhan (robustness): rata-rata profit, worst-case, dan win rate.
    """
    rl_policy = lambda state, env: agent.select_action(state, greedy=True)
    strategies = {
        "RL Agent (Q-Learning)": rl_policy,
        "Rule-Based Clearance": rule_based_clearance_policy,
        "Fixed Price (Normal)": fixed_price_policy,
        "Random Pricing": random_policy,
    }

    profit_matrix = {name: [] for name in strategies}
    sell_through_matrix = {name: [] for name in strategies}
    rl_wins_vs_fixed = 0
    rl_wins_vs_rule = 0

    for i in range(num_trials):
        s = base_seed + i
        ep_profits = {}
        for name, fn in strategies.items():
            summary, _ = simulate_policy(env_params, fn, seed=s)
            ep_profits[name] = summary["total_profit"]
            profit_matrix[name].append(summary["total_profit"])
            sell_through_matrix[name].append(summary["sell_through_pct"])

        if ep_profits["RL Agent (Q-Learning)"] >= ep_profits["Fixed Price (Normal)"]:
            rl_wins_vs_fixed += 1
        if ep_profits["RL Agent (Q-Learning)"] >= ep_profits["Rule-Based Clearance"]:
            rl_wins_vs_rule += 1

    rows = []
    for name in strategies:
        arr = np.array(profit_matrix[name])
        rows.append({
            "Strategi": name,
            "Rata-rata Profit ($)": round(float(np.mean(arr)), 2),
            "Worst-Case Profit ($)": round(float(np.min(arr)), 2),
            "Best-Case Profit ($)": round(float(np.max(arr)), 2),
            "Rata-rata Sell-Through (%)": round(float(np.mean(sell_through_matrix[name])), 1),
        })

    mc_df = pd.DataFrame(rows)
    stats = {
        "win_rate_vs_fixed": round((rl_wins_vs_fixed / max(1, num_trials)) * 100, 1),
        "win_rate_vs_rule": round((rl_wins_vs_rule / max(1, num_trials)) * 100, 1),
        "num_trials": num_trials,
    }
    return mc_df, stats
