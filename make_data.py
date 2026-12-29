"""Create made-up claim notes with their correct JSON answers."""
import json
import os
import random
from datetime import date, timedelta

SYSTEM = "Extract the claim details as JSON."

# code -> (wording used for training, different wording kept for the test)
CAUSES = {
    "WTR": (["a pipe burst", "the washing machine flooded", "water leaked through the ceiling"],
            ["the hot water tank gave way", "a toilet overflowed"]),
    "FIR": (["a kitchen fire broke out", "an electrical fire started", "the garage caught fire"],
            ["flames spread from the stove", "a space heater set the curtains alight"]),
    "THF": (["someone broke in and stole items", "a bike was stolen", "burglars took electronics"],
            ["jewellery went missing after a break-in", "thieves emptied the shed"]),
    "VEH": (["a car was rear-ended", "the vehicle hit a guardrail", "a truck sideswiped the car"],
            ["the sedan collided with a pole", "another driver backed into the van"]),
    "WND": (["strong winds tore off shingles", "a storm knocked a tree onto the roof", "hail damaged the siding"],
            ["a gale ripped the fence down", "wind blew in a window"]),
}
TRAIN_NOTES = ["On {d}, {c}. Damage is about {a}. {h}",
               "Caller reports that {c} on {d}. Estimate: {a}. {h}",
               "{h} Loss date {d}: {c}. Approx. cost {a}."]
TEST_NOTES = ["Hi, I need to file a claim. {c} back on {d} and repairs may run {a}. {h}",
              "Note from agent: insured says {c}. Happened {d}. {h} Value {a}."]


def make_example(rng, test):
    """Build one chat-format example. Test examples use wording never seen in training."""
    code = rng.choice(list(CAUSES))
    cause = rng.choice(CAUSES[code][1 if test else 0])
    day = date(2026, 1, 1) + timedelta(days=rng.randrange(350))
    band = rng.choice([(300, 4999), (5000, 19999), (20000, 60000)])
    amount = round(rng.randint(*band), -2)
    hurt = rng.random() < 0.2
    injury = rng.choice(["One person was injured.", "A family member was taken to hospital."] if hurt
                        else ["No one was hurt.", "No injuries."])
    # Our made-up business rule, which the model has to learn from examples
    priority = "P1" if hurt or amount >= 20000 else "P2" if amount >= 5000 else "P3"
    money = rng.choice([f"${amount:,}", f"{amount} dollars", f"CAD {amount:,}"])
    when = f"{day.strftime('%B')} {day.day}, {day.year}"
    note = rng.choice(TEST_NOTES if test else TRAIN_NOTES).format(d=when, c=cause, a=money, h=injury)
    answer = {"cause": code, "loss_date": day.isoformat(), "amount": amount, "priority": priority}
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": note},
                         {"role": "assistant", "content": json.dumps(answer)}]}


def main():
    os.makedirs("data", exist_ok=True)
    rng = random.Random(42)
    for name, count, test in [("train", 400, False), ("valid", 50, False), ("test", 40, True)]:
        with open(f"data/{name}.jsonl", "w") as f:
            for _ in range(count):
                f.write(json.dumps(make_example(rng, test)) + "\n")
        print(f"data/{name}.jsonl: {count} examples")


if __name__ == "__main__":
    main()
