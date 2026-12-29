# Instruction tuning on a Mac, start to finish

Fine-tune a small language model on your own Mac with one command, and see whether it beat a good prompt.

The task: read a made-up insurance claim note and return JSON.

> **Note:** Note from agent: insured says a toilet overflowed. Happened May 18, 2026. No injuries. Value 5300 dollars.
>
> **Answer:** `{"cause": "WTR", "loss_date": "2026-05-18", "amount": 5300, "priority": "P2"}`

The cause codes and the priority rule are invented, so the model can't know them already. It has to be told in the prompt or learn them from examples.

## Run it

You need a Mac with Apple silicon, Python 3.11 or later, and several GB of free disk space for the model.

```bash
git clone https://github.com/premraj0212/llm-finetuning.git
cd llm-finetuning
./run.sh
```

That one command:

1. sets up a Python environment in `.venv`
2. downloads [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B) and shrinks it to 4-bit
3. makes 400 training, 50 validation and 40 test notes
4. scores the model before training, with a short prompt and with a detailed one
5. fine-tunes it with LoRA
6. scores it again and saves a before-and-after table in `results/`

The model is downloaded only the first time.

## Results

My runs on an M4 Pro MacBook Pro. Each cell is correct answers out of 40 test notes.

| Field | Before, short prompt | Before, detailed prompt | After 200 steps, short prompt | After 600 steps, short prompt |
|---|---|---|---|---|
| Valid JSON | 40 | 40 | 40 | 40 |
| `cause` | 0 | 29 | 40 | 40 |
| `loss_date` | 0 | 40 | 40 | 40 |
| `amount` | 0 | 40 | 40 | 40 |
| `priority` | 0 | 22 | 25 | 38 |

The short prompt is only "Extract the claim details as JSON." The detailed prompt lists the keys, the codes and the priority rule.

What this shows:

- **The zeros are about format.** Before training, the model read the note but made up its own key names.
- **A detailed prompt was enough for dates and amounts.** Fine-tuning added nothing there.
- **Fine-tuning helped with the codes and the rule.** The model learned both from examples, without being told either.
- **The priority rule took longer to learn.** At 200 steps the score was close to the detailed prompt's. At 600 steps it was well ahead.

## What the results don't show

- **The notes come from templates.** Real notes are messier, so expect lower scores on them.
- **The test set is small.** With 40 notes, a difference of two or three means little. Always answering `P1` would get 17 right.
- **I picked 600 steps after seeing test scores,** which makes 38 look a little better than it should.
- **The validation notes use the same templates as the training notes.** A good validation score is not proof that the model handles new wording. The test notes do use new wording.

In a real system I would have the model extract the amount and whether anyone was hurt, then work out the priority in ordinary code.

## Change things

Options go after the command:

```bash
./run.sh --iters 200                       # train for fewer steps
./run.sh --hf-model Qwen/Qwen3.5-0.8B      # try a smaller model
./run.sh --iters 1000 --split valid        # compare settings on the validation notes
./run.sh --help                            # see every option
```

Use `--split valid` while you try settings, and keep the test notes for one final check.

To train on your own task, change the examples in `make_data.py`, and the field names and detailed prompt in `score.py`. Each training example is one line of JSON with an instruction, an input and the answer you want:

```json
{"messages": [{"role": "system", "content": "the instruction"}, {"role": "user", "content": "the input"}, {"role": "assistant", "content": "the answer"}]}
```

## The files

| File | What it does |
|---|---|
| `run.sh` | Sets up Python, then starts `run.py` |
| `run.py` | Runs every step in order and prints each command |
| `make_data.py` | Makes the notes and their answers |
| `score.py` | Asks the model for answers and counts the correct ones |
| `tests/` | Checks the data, scoring and report code without needing a model |

## How the training works

[MLX LM](https://github.com/ml-explore/mlx-lm) does the training with LoRA. The original model stays frozen, and a small set of extra weights is trained beside it. At each step the model predicts the answers for two notes, and the extra weights are nudged to make the right answers more likely. `--mask-prompt` means only the answer is graded, not the note.

## Data and license

All notes are synthetic. No real claims or people are involved. The code is under the MIT license. The model isn't included here and has its own license on its Hugging Face page.
