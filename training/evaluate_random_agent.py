import csv
import statistics
from pathlib import Path

from environment.racing_env import RacingEnv

TRACK_NAMES = ["yas_marina"]
EPISODES = 10
MAX_EPISODE_STEPS = 12_000
EVALUATION_SEED = 1000
OUTPUT_CSV = Path("random_agent_results.csv")


def mean_std(values):
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None)


def main():
    env = RacingEnv(track_names=TRACK_NAMES, max_episode_steps=MAX_EPISODE_STEPS, start_speed=0.0,)

    env.action_space.seed(EVALUATION_SEED)
    results = []

    try:
        for episode in range(EPISODES):
            obs, info = env.reset(seed=EVALUATION_SEED + episode)

            total_reward = 0.0
            steps = 0
            terminated = False
            truncated = False
            final_info = info

            while not (terminated or truncated):
                # Случайно действие от допустимото action_space.
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)

                total_reward += float(reward)
                steps += 1
                final_info = info

            reward_components = final_info.get("reward_components", {})
            success = (
                final_info.get("lap_completed", False)
                and reward_components.get("lap_completion_reward", 0) > 0
                and final_info.get("within_track", False)
                and final_info.get("tire_count_outside", 0) == 0
            )

            lap_time = steps / 120.0 if success else None

            result = {
                "episode": episode + 1,
                "reward": total_reward,
                "steps": steps,
                "success": int(success),
                "lap_time": lap_time,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "lap_completed": bool(final_info.get("lap_completed", False)),
                "within_track": bool(final_info.get("within_track", False)),
                "tire_count_outside": final_info.get("tire_count_outside", 0),
            }
            results.append(result)

            print(f"Episode {episode + 1}/{EPISODES} | Reward: {total_reward:.2f} | Steps: {steps} | Success: {'YES' if success else 'NO'} | Lap time: {lap_time if lap_time is not None else 'N/A'}")
    finally:
        env.close()

    rewards = [row["reward"] for row in results]
    step_counts = [row["steps"] for row in results]
    successful_lap_times = [row["lap_time"] for row in results if row["lap_time"] is not None]

    reward_mean, reward_std = mean_std(rewards)
    steps_mean, steps_std = mean_std(step_counts)
    success_rate = 100.0 * sum(row["success"] for row in results) / len(results)
    lap_time_mean, lap_time_std = mean_std(successful_lap_times)

    print("\n========== RANDOM AGENT SUMMARY ==========")
    print(f"Episodes: {len(results)}")
    print(f"Mean reward: {reward_mean:.2f}")
    print(f"Reward SD: {reward_std:.2f}" if reward_std is not None else "Reward SD: N/A")
    print(f"Mean steps: {steps_mean:.2f}")
    print(f"Steps SD: {steps_std:.2f}" if steps_std is not None else "Steps SD: N/A")
    print(f"Success rate: {success_rate:.2f}%")

    if successful_lap_times:
        print(f"Mean successful lap time: {lap_time_mean:.2f} s")
        print(
            f"Lap time SD: {lap_time_std:.2f} s"
            if lap_time_std is not None else "Lap time SD: N/A (n=1)"
)
    else:
        print("Successful lap time: N/A (no successful laps)")

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nDetailed results saved to: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()