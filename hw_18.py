import os
import gymnasium as gym
import numpy as np
import imageio
from huggingface_sb3 import load_from_hub
from stable_baselines3 import PPO
 
 
def load_rl_model(repo_id, filename, algo_class=PPO):
    checkpoint_path = load_from_hub(repo_id=repo_id, filename=filename)
    model = algo_class.load(checkpoint_path)
    return model
 
 
def run_episode_and_capture_frames(model, env_id, max_steps=1000, deterministic=True, seed=42):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, info = env.reset(seed=seed)
 
    frames = [env.render()]
    total_reward = 0.0
    steps_done = 0
 
    for step in range(max_steps):
        action, _states = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
 
        frames.append(env.render())
        total_reward += reward
        steps_done += 1
 
        if terminated or truncated:
            break
 
    env.close()
    return frames, total_reward, steps_done
 
 
def save_frames_as_gif(frames, output_path="scene.gif", fps=30):
    imageio.mimsave(output_path, frames, fps=fps)
    return output_path
 
 
def save_frames_as_mp4(frames, output_path="scene.mp4", fps=30):
    imageio.mimsave(output_path, frames, fps=fps, codec="libx264")
    return output_path
 
 
def save_sample_frames_as_images(frames, output_dir="frames", n_samples=6):
    os.makedirs(output_dir, exist_ok=True)
    indices = np.linspace(0, len(frames) - 1, n_samples, dtype=int)
    saved_paths = []
 
    for i, idx in enumerate(indices):
        path = os.path.join(output_dir, f"frame_{i:02d}_step{idx}.png")
        imageio.imwrite(path, frames[idx])
        saved_paths.append(path)
 
    return saved_paths
 
 
if __name__ == "__main__":
    REPO_ID = "sb3/ppo-LunarLander-v2"
    FILENAME = "ppo-LunarLander-v2.zip"
    ENV_ID = "LunarLander-v3"
 
    model = load_rl_model(REPO_ID, FILENAME, algo_class=PPO)
 
    frames, total_reward, steps_done = run_episode_and_capture_frames(
        model, ENV_ID, max_steps=1000, deterministic=True, seed=42
    )
    print(steps_done, total_reward)
 
    save_frames_as_gif(frames, "scene.gif", fps=30)
    save_sample_frames_as_images(frames, "frames", n_samples=6)