
import csv
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from environment.racing_env import RacingEnv


PROJECT_DIR = Path(__file__).resolve().parent.parent

MODELS = {
    "seed_42": PROJECT_DIR / "training/models/seed42/checkpoints42/ppo_racing_agent_6299748_steps.zip",
    "seed_43": PROJECT_DIR / "training/models/seed42/checkpoints43/ppo_racing_agent_6299748_steps.zip",
    "seed_44": PROJECT_DIR / "training/models/seed42/checkpoints44/ppo_racing_agent_6299748_steps.zip",

}

EPISODES = 10
MAX_EPISODE_STEPS = 48000
EVALUATION_SEED = 1000

RESULTS_DIR = PROJECT_DIR / "training/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model_name, model_path, env):
    model = PPO.load(str(model_path), device="cpu")

    results = []

    for episode in range(EPISODES):
        obs, info = env.reset(seed=EVALUATION_SEED + episode)

        total_reward = 0.0
        steps = 0
        success = False

        start_time = time.perf_counter()

        while steps < MAX_EPISODE_STEPS:
            action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)
            steps += 1

            if info.get("lap_completed", False):
                success = True

            if terminated or truncated:
                break

        elapsed = time.perf_counter() - start_time

        lap_time = steps / 120.0 if success else None

        result = {
            "model": model_name,
            "episode": episode + 1,
            "reward": total_reward,
            "steps": steps,
            "success": int(success),
            "lap_time": lap_time,
            "evaluation_time": elapsed,
        }

        results.append(result)

        print(
            f"{model_name} | Episode {episode + 1}/{EPISODES} | "
            f"Reward: {total_reward:.2f} | "
            f"Steps: {steps} | "
            f"Success: {success}"
        )

    return results


def main():
    env = RacingEnv(
        track_names=["yas_marina"],
        max_episode_steps=MAX_EPISODE_STEPS,
        start_speed=0.0,
    )

    all_results = []

    try:
        for model_name, model_path in MODELS.items():
            if not model_path.exists():
                print(f"Model not found: {model_path}")
                continue

            print(f"\nEvaluating {model_name}...")

            results = evaluate_model(model_name, model_path, env)
            all_results.extend(results)

    finally:
        env.close()

    csv_path = RESULTS_DIR / "ppo_evaluation.csv"

    if all_results:
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=all_results[0].keys()
            )
            writer.writeheader()
            writer.writerows(all_results)

        print(f"\nResults saved to: {csv_path}")

    print("\nEvaluation summary:")

    for model_name in MODELS:
        rows = [r for r in all_results if r["model"] == model_name]

        if not rows:
            continue

        rewards = [r["reward"] for r in rows]
        success_rate = np.mean([r["success"] for r in rows]) * 100

        print(
            f"{model_name}: "
            f"Mean reward = {np.mean(rewards):.2f} ± {np.std(rewards):.2f}, "
            f"Success rate = {success_rate:.1f}%"
        )


if __name__ == "__main__":
    main()
