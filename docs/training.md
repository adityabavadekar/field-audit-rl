# Training FieldAudit-RL policies

Run the commands from the repository root after [setting up the environment](../README.md#quick-start). The examples use Qwen2.5-3B-Instruct. The [training plots](../README.md#training) include separate Qwen3-4B runs.

## Training loop

1. **Optional supervised warm start.** The [SFT script](../scripts/sft_warmstart.py) runs an oracle policy, validates its demonstrations, and trains a LoRA adapter to predict tool calls from the inspection history.
2. **Policy optimization.** The [GRPO script](../scripts/train_grpo.py) samples multiple attempts at the same mission. It compares rewards within each group to weight the updates. If all attempts earn the same reward, the group provides no preference between them.
3. **Evaluation.** Compare the starting policy and trained adapter on the same held-out missions. Track both [exact passes and mean reward](../README.md#scoring). A falling training loss measures how well the model predicts the demonstrated calls.

## CPU checks

```sh
uv run python scripts/sft_warmstart.py --dry-run --output-dir runs/sft_check
uv run python scripts/train_grpo.py --dry-run --steps 2 --group-size 2 \
  --prompts-per-step 1 --output-dir runs/grpo_check
```

The SFT check collects and validates demonstrations. The GRPO check exercises environment rollouts and reward grouping. Neither check updates model weights or tests GPU memory.

## GPU setup and training commands

After `uv sync --frozen`, install a CUDA-compatible PyTorch build in the project environment and add the training dependencies. Use `--no-sync` to keep these additional packages installed.

```sh
uv pip install "torch>=2.4" "transformers>=4.49" "peft>=0.14" "bitsandbytes>=0.45" "accelerate>=1.2"

uv run --no-sync python scripts/sft_warmstart.py \
  --model Qwen/Qwen2.5-3B-Instruct --output-dir runs/sft

uv run --no-sync python scripts/train_grpo.py \
  --model Qwen/Qwen2.5-3B-Instruct --resume-dir runs/sft/sft_adapter \
  --seed-start 30000 --seed-end 99999 --output-dir runs/grpo
```

For a GRPO-only comparison, omit `--resume-dir` and choose a separate output directory. Keep the evaluation suite, model, and tool budgets fixed across comparisons. Reserve seeds 20,000–29,999 for SFT and 30,000–99,999 for GRPO. Keep frozen evaluation episodes out of both datasets.
