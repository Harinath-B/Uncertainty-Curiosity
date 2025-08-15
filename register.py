import gymnasium as gym
from gymnasium.envs.registration import register

register(
    id='CustomPlatform-v0',
    entry_point='custom_platform_env:CustomPlatformEnv',
)