import csv
import time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from environment.racing_env import RacingEnv

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODELS = [
    ("seed_42_final", PROJECT_DIR / "training/models/seed42/ppo_racing_agent.zip", ),
    ("seed_43_final", PROJECT_DIR / "training/models/seed43/ppo_racing_agent.zip", ),
    ("seed_44_final", PROJECT_DIR / "training/models/seed44/ppo_racing_agent.zip", ),
]

EPISODES = 1
MAX_EPISODE_STEPS = 12000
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

            if (
                info.get("lap_completed", False)
                and info.get("reward_components", {}).get(
                    "lap_completion_reward", 0
                ) > 0
                and info.get("within_track", False)
                and info.get("tire_count_outside", 0) == 0
            ):
                success = True

            if terminated or truncated:
                print(
                    f"Episode ended: "
                    f"terminated={terminated}, "
                    f"truncated={truncated}, "
                    f"lap_completed={info.get('lap_completed')}, "
                    f"lap_count={info.get('lap_count')}, "
                    f"within_track={info.get('within_track')}, "
                    f"tire_count_outside={info.get('tire_count_outside')}"
                )
                break

        elapsed = time.perf_counter() - start_time

        lap_time = steps / 120.0 if success else None

        result = {
            "model": model_name,
            "episode": episode + 1,
            "evaluation_seed": EVALUATION_SEED + episode,
            "reward": total_reward,
            "steps": steps,
            "success": int(success),
            "lap_time": lap_time,
            "evaluation_time": elapsed,
        }

        results.append(result)

        print(
            f"{model_name} | "
            f"Episode {episode + 1}/{EPISODES} | "
            f"Reward: {total_reward:.2f} | "
            f"Steps: {steps} | "
            f"Success: {success} | "
            f"Lap time: {lap_time if lap_time is not None else 'N/A'}"
        )

    return results


def calculate_statistics(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return None, None

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else None

    return mean, std


def main():
    env = RacingEnv(
        track_names=["yas_marina"],
        max_episode_steps=MAX_EPISODE_STEPS,
        start_speed=0.0,
    )

    all_results = []

    try:
        for model_name, model_path in MODELS:
            if not model_path.exists():
                print(f"Model not found: {model_path}")
                continue

            print(f"\nEvaluating {model_name}...")
            results = evaluate_model(model_name, model_path, env)
            all_results.extend(results)

    finally:
        env.close()

    if not all_results:
        print("No evaluation results.")
        return

    # Save detailed episode results
    detailed_path = RESULTS_DIR / "ppo_evaluation.csv"

    with open(detailed_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(all_results)

    summary_rows = []


    for model_name, _ in MODELS:
        rows = [
            result
            for result in all_results
            if result["model"] == model_name
        ]

        if not rows:
            continue

        rewards = [r["reward"] for r in rows]
        steps = [r["steps"] for r in rows]
        successes = [r["success"] * 100 for r in rows]

        successful_lap_times = [
            r["lap_time"]
            for r in rows
            if r["success"] and r["lap_time"] is not None
        ]

        reward_mean, reward_std = calculate_statistics(rewards)
        steps_mean, steps_std = calculate_statistics(steps)
        success_mean, success_std = calculate_statistics(successes)
        lap_time_mean, lap_time_std = calculate_statistics(
            successful_lap_times
        )

        summary = {
            "model": model_name,
            "episodes": len(rows),
            "reward_mean": reward_mean,
            "reward_std": reward_std,
            "steps_mean": steps_mean,
            "steps_std": steps_std,
            "success_rate_mean": success_mean,
            "success_rate_std": success_std,
            "successful_laps": len(successful_lap_times),
            "lap_time_mean": lap_time_mean,
            "lap_time_std": lap_time_std,
        }

        summary_rows.append(summary)

        print(
            f"\n{model_name}:"
            f"\n  Reward: {reward_mean:.2f} ± "
            f"{reward_std if reward_std is not None else 'N/A'}"
            f"\n  Steps: {steps_mean:.2f} ± "
            f"{steps_std if steps_std is not None else 'N/A'}"
            f"\n  Success rate: {success_mean:.2f}% ± "
            f"{success_std if success_std is not None else 'N/A'}"
            f"\n  Successful laps: {len(successful_lap_times)}/{len(rows)}"
            f"\n  Lap time: "
            f"{lap_time_mean if lap_time_mean is not None else 'N/A'} ± "
            f"{lap_time_std if lap_time_std is not None else 'N/A'}"
        )


    summary_path = RESULTS_DIR / "ppo_evaluation_summary.csv"

    if summary_rows:
        with open(summary_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=summary_rows[0].keys(),
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    print("\nOVERALL RESULTS ACROSS TRAINING SEEDS")
    print("=" * 75)

    overall_metrics = [
        "reward_mean",
        "steps_mean",
        "success_rate_mean",
    ]

    overall_rows = []

    for metric in overall_metrics:
        values = [
            row[metric]
            for row in summary_rows
            if row[metric] is not None
        ]

        mean, std = calculate_statistics(values)

        overall_rows.append({
            "metric": metric,
            "mean_across_seeds": mean,
            "std_across_seeds": std,
        })

        print(
            f"{metric}: {mean:.2f} ± "
            f"{std if std is not None else 'N/A'}"
        )

    overall_path = RESULTS_DIR / "ppo_evaluation_overall.csv"

    with open(overall_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=overall_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(overall_rows)

    print("\nEvaluation completed.")
    print(f"Detailed results: {detailed_path}")
    print(f"Per-model summary: {summary_path}")
    print(f"Overall summary: {overall_path}")


if __name__ == "__main__":
    main()
