# AVQA and Talker E2E metrics

These plots use individual optimizer updates and measured validation checkpoints. The CSVs contain unsmoothed aggregate values. Model weights, per-sample generations and audio are outside this bundle.

## AVQA

Phase 1 is the 40-update cache-off preset. Phase 2 is the 50-update optimization bundle. Each checkpoint evaluates the same 1,911 fixed questions. Val-core is the logged `val-core/avqa_r1_6k/reward/mean@1`, checked against official exact-choice regrading. Training response length uses tokens; validation length uses characters.

The Pearson statistic compares the sampled-action probabilities of rollout and actor. The K3 KL estimates KL from the rollout policy to the actor's old policy on response tokens. `actor_ppo_kl` is the separate actor loss diagnostic. Reference KL was disabled. The long runs used one seed and independently sampled trajectories on eight H200 GPUs with development dependencies. The 4-update Megatron and 2-update FSDP2 smoke tests exercise the split PR paths under a compatibility runtime.

- [Long-run validation](avqa_validation.png) and [training diagnostics](avqa_training.png)
- [Split PR E2E smoke tests](avqa_split_e2e.png)
- [Validation CSV](avqa_validation.csv) and [training CSV](avqa_training.csv)

## Talker

The native PyTorch run completed 50 full-parameter Talker updates on a single H200. Its fixed audio cohort contains four texts with two seeds each. Reported validation metrics are Whisper reward, character error rate and duration. Number-normalized CER harmonizes written forms of the four numbers at the end of the fixed prompts. The training CSV reports 32 sampled audios per update.

Talker logs low-variance reference KL against the frozen initial policy. The sampling/replay panel measures the maximum absolute difference in selected codec-0 and natural EOS log-probabilities before each update. This run did not log Pearson correlation. The small smoke cohort and the native reference scope limit the quality conclusions.

- [Fixed audio validation](talker_validation.png) and [training diagnostics](talker_training.png)
- [Validation CSV](talker_validation.csv) and [training CSV](talker_training.csv)

[Source aggregate hashes](SOURCE_METRICS_SHA256.txt)
