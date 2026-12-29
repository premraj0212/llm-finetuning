"""Score the model on held-out claim notes, before or after fine-tuning."""
import argparse
import json
import re

FIELDS = ["cause", "loss_date", "amount", "priority"]

DETAILED = """Extract the claim details as JSON with exactly these keys:
cause: WTR (water), FIR (fire), THF (theft), VEH (vehicle) or WND (wind or storm)
loss_date: YYYY-MM-DD
amount: a whole number
priority: P1 if anyone was hurt or amount is 20000 or more, else P2 if amount is 5000 or more, else P3
Reply with the JSON only."""


def parse_reply(reply):
    """Return the JSON object in a model reply, or None if there isn't one."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        got = json.loads(match.group()) if match else None
    except json.JSONDecodeError:
        return None
    return got if isinstance(got, dict) else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="./qwen3.5-2b-4bit")
    p.add_argument("--adapter", help="folder of the fine-tuned adapter")
    p.add_argument("--detailed", action="store_true", help="explain the format and rules in the prompt")
    p.add_argument("--split", choices=["valid", "test"], default="test",
                   help="use valid while choosing settings, test for the final check")
    p.add_argument("--save", help="also write the scores to this JSON file")
    p.add_argument("--show-misses", action="store_true", help="print every wrong answer")
    args = p.parse_args()

    from mlx_lm import generate, load  # imported here so the tests run without MLX

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    with open(f"data/{args.split}.jsonl") as f:
        rows = [json.loads(line)["messages"] for line in f]
    right = dict.fromkeys(FIELDS, 0)
    valid = 0

    for i, (system, user, gold) in enumerate(rows):
        if args.detailed:
            system = {"role": "system", "content": DETAILED}
        prompt = tokenizer.apply_chat_template([system, user], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        reply = generate(model, tokenizer, prompt=prompt, max_tokens=150)
        want = json.loads(gold["content"])
        got = parse_reply(reply)
        valid += got is not None
        hits = {k: got is not None and got.get(k) == want[k] for k in FIELDS}
        for k in FIELDS:
            right[k] += hits[k]
        if i < 3 or (args.show_misses and not all(hits.values())):
            print(f"\nNOTE:   {user['content']}\nWANTED: {gold['content']}\nGOT:    {reply.strip()}")

    n = len(rows)
    print(f"\nValid JSON: {valid}/{n}")
    for k in FIELDS:
        print(f"{k:10s} {right[k]}/{n}")
    if args.save:
        with open(args.save, "w") as f:
            json.dump({"total": n, "valid_json": valid, **right}, f)


if __name__ == "__main__":
    main()
