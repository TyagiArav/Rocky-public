from gymnasium.envs.registration import register

register(id="RockyPush-v0", entry_point="rocky.sim.push_env:RockyPushEnv", max_episode_steps=100)
