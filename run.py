"""Do everything: get the model, make the data, score, fine-tune, score again.

Each step is an ordinary command, printed before it runs, so you can also run any of them by hand.
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


def step(title, *command):
    print(f"\n=== {title}\n$ {shlex.join(['python', *command])}", flush=True)
    subprocess.run([sys.executable, *command], check=True)


def write_report(path, title, runs):
    """Turn the saved scores into a Markdown table, one column per run."""
    names = list(runs)
    lines = [f"# {title}", "", "| Field | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for field in ["valid_json", "cause", "loss_date", "amount", "priority"]:
        cells = [f"{runs[n][field]}/{runs[n]['total']}" for n in names]
        lines.append(f"| `{field}` | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    print(f"\n{text}\nSaved to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hf-model", default="Qwen/Qwen3.5-2B", help="model to download from Hugging Face")
    p.add_argument("--model-dir", help="where the 4-bit copy goes (default: named after the model)")
    p.add_argument("--iters", type=int, default=600, help="training steps")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--num-layers", type=int, default=16, help="how many layers get LoRA weights")
    p.add_argument("--split", choices=["valid", "test"], default="test",
                   help="use valid while trying settings, test for the final check")
    args = p.parse_args()

    model = args.model_dir or args.hf_model.split("/")[-1].lower() + "-4bit"
    name = f"{Path(model).name}-{args.iters}-steps"
    adapter = Path("adapters") / name
    results = Path("results")
    results.mkdir(exist_ok=True)

    if Path(model, "config.json").exists():
        print(f"Using the model already in {model}")
    else:
        step("Download the model and shrink it to 4-bit",
             "-m", "mlx_lm", "convert", "--hf-path", args.hf_model, "--mlx-path", model, "-q")
    step("Make the data", "make_data.py")

    runs = {}

    def score(title, *extra):
        out = results / "last_score.json"
        step(f"Score: {title}", "score.py", "--model", model, "--split", args.split, "--save", str(out), *extra)
        runs[title] = json.loads(out.read_text())
        out.unlink()

    score("Before, short prompt")
    score("Before, detailed prompt", "--detailed")
    step("Fine-tune with LoRA",
         "-m", "mlx_lm", "lora", "--model", model, "--train", "--data", "data", "--mask-prompt",
         "--iters", str(args.iters), "--batch-size", str(args.batch_size),
         "--learning-rate", str(args.learning_rate), "--num-layers", str(args.num_layers),
         "--adapter-path", str(adapter))
    score("After, short prompt", "--adapter", str(adapter))
    write_report(results / f"{name}-{args.split}.md", f"{name}, {args.split} notes", runs)


if __name__ == "__main__":
    main()
