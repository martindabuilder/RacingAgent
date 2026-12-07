
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt

EVENT_FILE = (
    "training/logs/logs42/tensorboard/ppo_racing_agent_1/"
    "events.out.tfevents.1796463022.DESKTOP-AN134UL.1968.0"
)

acc = EventAccumulator(EVENT_FILE)
acc.Reload()

tag = "rollout/ep_rew_mean"
events = acc.Scalars(tag)

steps = [event.step for event in events]
rewards = [event.value for event in events]

plt.figure(figsize=(12, 6))
plt.plot(steps, rewards)
plt.xlabel("Обучителни стъпки")
plt.ylabel("Средна награда за епизод")
plt.title("Крива на обучението на PPO агента")
plt.grid(True)
plt.tight_layout()

plt.savefig("training_curve.png", dpi=300)
plt.show()

print(f"Записани точки: {len(events)}")
print(f"Първа стъпка: {steps[0]}")
print(f"Последна стъпка: {steps[-1]}")
print("Графиката е записана в training_curve.png")
