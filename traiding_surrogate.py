import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional, Tuple
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.sgb.sgb import GDB
import polars as pl
import torch
from torch import nn

class TradingEnv(gym.Env):
    """Trading environment with enhanced features."""

    def __init__(
        self,
        price_data: np.ndarray,
        lookback: int,
        initial_balance: float,
        transaction_cost: float,
        max_position: float,
        start_step: int = 0,
        action_smoothing_coef: float = 0.9,
    ):
        super().__init__()

        self.current_step = lookback + start_step
        self.price_data = price_data
        self.lookback = lookback
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        self.action_smoothing_coef = action_smoothing_coef

        self.rewards = []

        self.observation_space = spaces.Dict({
            "price": spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.lookback,), dtype=np.float32
            ),
            "position_size": spaces.Box(
                low=-1.0, high=1.0, shape=(1,), dtype=np.float32
            ),
            "datetime": spaces.Box(
                low=0, high=np.inf, shape=(1,), dtype=np.float32
            ),
        })

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

        self.prev_action = 0.0
        self.reset()

    def reset(self, seed: Optional[int] = None, hard=False, options: Optional[dict] = None):
        super().reset(seed=seed)
        if hard:
            self.current_step = self.lookback
        self.balance = self.initial_balance
        self.position_size = 0.0
        self.portfolio_value = self.initial_balance
        self.prev_action = 0.0
        self.episode_trades = 0

        self.rewards = []

        return self._get_observation(), {}

    def _get_observation(self, normalize: bool = True) -> dict:
        prices = self.price_data[self.current_step - self.lookback:self.current_step]

        if normalize:
            last_price = prices[-1]
            prices = prices - last_price
            prices = prices / np.abs(prices).max()

        return {
            "price": prices.astype(np.float32),
            "position_size": np.array([self.position_size], dtype=np.float32),
            "datetime": np.array([self.current_step], dtype=np.float32),
        }

    def step(self, action: np.ndarray) -> Tuple[dict, float, bool, bool, dict]:
        target_position = float(np.clip(action[0], -1.0, 1.0))

        current_price = self.price_data[self.current_step]
        self.current_step += 1
        next_price = self.price_data[self.current_step]

        position_change = abs(target_position - self.position_size)
        cost = position_change * self.transaction_cost

        if position_change > 0.01:
            self.episode_trades += 1
            
        self.position_size = target_position

        price_return = (next_price - current_price) / current_price
        pnl_ratio = self.position_size * price_return - cost
        pnl = pnl_ratio * self.portfolio_value

        self.portfolio_value += pnl


        reward = np.log((1 + pnl_ratio).clip(min=1e-12))

        self.rewards.append(reward)

        if self.current_step >= len(self.price_data) - self.lookback:
            self.current_step = self.lookback

        terminated = self.current_step >= len(self.price_data) - 1
        truncated = self.portfolio_value <= 0

        info = {
            "portfolio_value": self.portfolio_value,
            "position_size": self.position_size,
            "pnl": pnl,
            "cost": cost,
            "current_price": current_price,
            "episode_trades": self.episode_trades,
            "ep_reward_mean": np.mean(self.rewards) if self.rewards else 0,
        }

        return self._get_observation(), reward, terminated, truncated, info


class TradingDynamics:
    def __init__(self, env=None, price_data=None, device="cpu"):
        if env is not None:
            unwrapped = env.unwrapped
            self.price_data = torch.tensor(unwrapped.price_data, dtype=torch.float32, device=device)
            self.lookback = unwrapped.lookback
            self.initial_balance = unwrapped.initial_balance
            self.transaction_cost = unwrapped.transaction_cost
            self.max_position = unwrapped.max_position
        else:
            self.price_data = torch.tensor(price_data, dtype=torch.float32, device=device)
            self.lookback = 20
            self.initial_balance = 10000.0
            self.transaction_cost = 0.001
            self.max_position = 1.0
        
        self.device = torch.device(device)

    def step(self, state: dict, action: torch.Tensor) -> Tuple[dict, torch.Tensor]:
        """
        Args:
            state: {
                "price": [batch, lookback] or [lookback],
                "position_size": [batch, 1] or [1],
                "datetime": [batch, 1] or [1] (current_step index),
                "portfolio_value": [batch, 1] or [1]
            }
            action: [batch, 1] or [1] -> target position
        Returns:
            next_state: same structure as state
            reward: [batch] or scalar
        """
        squeeze = state["price"].dim() == 1
        if squeeze:
            state = {k: v.unsqueeze(0) for k, v in state.items()}
            action = action.unsqueeze(0)

        position_size = state["position_size"].squeeze(-1)
        current_step = state["datetime"].squeeze(-1).long()

        target_position = action.squeeze(-1).clamp(-1.0, 1.0)

        current_price = self.price_data[current_step]
        next_step = current_step + 1
        next_price = self.price_data[next_step]

        position_change = (target_position - position_size).abs()
        cost = position_change * self.transaction_cost

        price_return = (next_price - current_price) / current_price
        pnl_ratio = position_size * price_return - cost

        new_position_size = target_position

        reward = torch.log((1 + pnl_ratio).clamp(min=1e-12)) * 100

        batch_size = current_step.shape[0]
        next_prices = torch.zeros(batch_size, self.lookback, device=self.device)
        for i in range(batch_size):
            idx = next_step[i]
            raw = self.price_data[idx - self.lookback:idx]
            last = raw[-1]
            normalized = (raw - last) / raw.abs().max()
            next_prices[i] = normalized

        next_state = {
            "price": next_prices,
            "position_size": new_position_size.unsqueeze(-1),
            "datetime": next_step.float().unsqueeze(-1),
        }

        if squeeze:
            next_state = {k: v.squeeze(0) for k, v in next_state.items()}
            reward = reward.squeeze(0)

        return next_state, reward

    def reset(self, batch_size: int = 1, start_step: Optional[torch.Tensor] = None) -> dict:
        """Initialize state."""
        if start_step is None:
            start_step = torch.full((batch_size,), self.lookback, device=self.device)

        prices = torch.zeros(batch_size, self.lookback, device=self.device)
        for i in range(batch_size):
            idx = start_step[i].long()
            raw = self.price_data[idx - self.lookback:idx]
            last = raw[-1]
            prices[i] = (raw - last) / raw.abs().max()

        state = {
            "price": prices,
            "position_size": torch.zeros(batch_size, 1, device=self.device),
            "datetime": start_step.float().unsqueeze(-1),
            "portfolio_value": torch.full((batch_size, 1), self.initial_balance, device=self.device),
        }
        return state if batch_size > 1 else {k: v.squeeze(0) for k, v in state.items()}


class TradingFeaturesExtractor(nn.Module):
    """Custom feature extractor for the Dict observation space."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128):
        super().__init__()

        self.observation_space = observation_space
        self.features_dim = features_dim

        price_shape = observation_space["price"].shape[0]

        self.price_encoder = nn.Sequential(
            nn.Linear(price_shape, features_dim * 2),
            nn.ReLU(),
            nn.Linear(features_dim * 2, features_dim),
            nn.ReLU(),
        )

        self.combined = nn.Sequential(
            nn.Linear(features_dim + 1, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        price_features = self.price_encoder(observations["price"])
        combined = torch.cat([price_features, observations["position_size"]], dim=-1)
        return self.combined(combined)


class EnvInfoCallback(BaseCallback):
    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for i, info in enumerate(infos):
            self.logger.record(f"env_info/ep_reward_mean", info.get("ep_reward_mean", 0))
        return True

def make_custom_env(rank, num_envs: int, prices, max_episode_steps: int = 4096):
    def _init():
        
        len_prices = len(prices) - 60
        
        env = Monitor(gym.wrappers.TimeLimit(TradingEnv(
            price_data=prices,
            lookback=60,
            initial_balance=10000.0,
            transaction_cost=0.0001,
            max_position=1.0,
            action_smoothing_coef=0.9,
            start_step=rank * (len_prices // num_envs),
        ), max_episode_steps=max_episode_steps))
        env.reset(seed=rank)
        return env
    return _init

def create_envs(num_envs: int, prices, val_prices, max_episode_steps: int = 4096):
    env = SubprocVecEnv([make_custom_env(i, num_envs=num_envs, prices=prices, max_episode_steps=max_episode_steps) for i in range(num_envs)])
    
    val_env = Monitor(gym.wrappers.TimeLimit(TradingEnv(    
        price_data=val_prices,
        lookback=60,
        initial_balance=10000.0,
        transaction_cost=0.0001,
        max_position=1.0,
        action_smoothing_coef=0.9,
    ), max_episode_steps=4096))
    val_env.reset(seed=42)
    
    return env, val_env

if __name__ == "__main__":
    from stable_baselines3.common.vec_env import SubprocVecEnv
    total_timesteps = 500_000
    num_envs = 16
    
    prices = pl.read_parquet("../data/futures/dataset/train/BTCUSDT.parquet")
    prices = np.exp(prices.select("close").to_numpy().flatten())
    
    val_prices = pl.read_parquet("../data/futures/dataset/val/BTCUSDT.parquet")
    val_prices = np.exp(val_prices.select("close").to_numpy().flatten())
    
    
    env, val_env = create_envs(num_envs=num_envs, prices=prices, val_prices=val_prices, max_episode_steps=4096)


    surrogate_env = TradingDynamics(env=make_custom_env(0, num_envs=1, prices=prices, max_episode_steps=4096)(), device="cpu")
    net_arch = dict(pi=[256, 256], qf=[256, 256])

    policy_kwargs = dict(
        features_extractor_class=TradingFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=128),
        net_arch=net_arch,
        share_features_extractor=True,
    )

    # SAC
    
    # sac_model = SAC(
    #     "MultiInputPolicy",
    #     env,
    #     verbose=1,
    #     tensorboard_log="./logs/traiding_surrogate/",
    #     learning_rate=1e-4,
    #     buffer_size=100_000,
    #     batch_size=256,
    #     policy_kwargs=policy_kwargs,
    #     device="cpu",
    # )
    # sac_model.learn(total_timesteps=total_timesteps, callback=EnvInfoCallback())
    # sac_reward, _ = evaluate_policy(sac_model, env, n_eval_episodes=10)
    # print(f"SAC Mean Reward: {sac_reward:.2f}")
    # env.close()
    # env, val_env = create_envs(num_envs=num_envs, prices=prices, val_prices=val_prices, max_episode_steps=4096)
    
    # TD3
    from stable_baselines3 import TD3
    
    # td3_model = TD3(
    #     "MultiInputPolicy",
    #     env,
    #     verbose=1,
    #     tensorboard_log="./logs/traiding_surrogate/",
    #     learning_rate=3e-4,
    #     buffer_size=100_000,
    #     batch_size=2048,
    #     policy_kwargs=policy_kwargs,
    #     device="mps",
    # )
    # td3_model.learn(total_timesteps=total_timesteps, callback=EnvInfoCallback())
    # td3_reward, _ = evaluate_policy(td3_model, env, n_eval_episodes=10)
    # env.close()
    
    # print(f"TD3 Mean Reward: {td3_reward:.2f}")
    # env, val_env = create_envs(num_envs=num_envs, prices=prices, val_prices=val_prices, max_episode_steps=4096)
    
    # PPO
    from stable_baselines3 import PPO   
    ppo_model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log="./logs/traiding_surrogate/",
        learning_rate=1e-4,
        n_steps=2048,
        batch_size=256,
        policy_kwargs=policy_kwargs,
        device="mps",
    )
    ppo_model.learn(total_timesteps=total_timesteps, callback=EnvInfoCallback())
    ppo_reward, _ = evaluate_policy(ppo_model, val_env, n_eval_episodes=10)
    print(f"PPO Mean Reward: {ppo_reward:.2f}")
    env.close()
    val_env.close()
    env, val_env = create_envs(num_envs=num_envs, prices=prices, val_prices=val_prices, max_episode_steps=4096)
    

    # # GDB
    # gdb_model = GDB(
    #     "MultiInputPolicy",
    #     env,
    #     tensorboard_log="./logs/traiding_surrogate/",
    #     surrogate_env=surrogate_env,
    #     verbose=1,
    #     learning_rate=5e-5,
    #     n_steps=512,
    #     policy_kwargs=policy_kwargs,
    #     device="cpu",
    # )

    # gdb_model.learn(total_timesteps=total_timesteps, callback=EnvInfoCallback())
    # gdb_reward, _ = evaluate_policy(gdb_model, val_env, n_eval_episodes=10)
    # print(f"GDB Mean Reward: {gdb_reward:.2f}")
    # env.close()
    # val_env.close()