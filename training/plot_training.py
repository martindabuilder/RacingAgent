
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
from pathlib import Path

EVENT_DIRS = {
    "Seed 42": "training/logs/logs42/tensorboard/ppo_racing_agent_1",
    "Seed 43": "training/logs/logs43/tensorboard/ppo_racing_agent_1",
    "Seed 44": "training/logs/logs44/tensorboard/ppo_racing_agent_1",
}

tag = "rollout/ep_rew_mean"

plt.figure(figsize=(12, 6))

for seed_name, event_dir in EVENT_DIRS.items():
    event_files = sorted(Path(event_dir).glob("events.out.tfevents.*"))

    if not event_files:
        print(f"No event file found for {seed_name}")
        continue

    event_file = event_files[-1]

    acc = EventAccumulator(str(event_file))
    acc.Reload()

    events = acc.Scalars(tag)

    if not events:
        print(f"No data found for {seed_name}")
        continue

    steps = [event.step for event in events]
    rewards = [event.value for event in events]

    plt.plot(steps, rewards, label=seed_name)

    print(f"\n{seed_name}")
    print(f"Recorded points: {len(events)}")
    print(f"First step: {steps[0]}")
    print(f"Last step: {steps[-1]}")

plt.xlabel("Обучителни стъпки")
plt.ylabel("Средна награда за епизод")
plt.title("Криви на обучението на PPO агента за три различни seed-а")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("training_curve_3_seeds.png", dpi=300)
plt.show()

print("\nГрафиката е записана в training_curve_3_seeds.png")
