# Skim 2.0

Evaluate the English Skim 2.0 checkpoint with Hugging Face Jobs. The runner verifies the release manifest and its file hashes before importing the custom loader. Only the packed SafeTensors option is needed for this run.

## Reproduce

From the leaderboard checkout, use Bash and a fresh Python 3.12 environment. Review the model code before running it. Export `HF_TOKEN` with Jobs access, read access to the public datasets and write access to a fresh private results bucket.

```bash
python -m pip install -r skim2/requirements-client.txt
DRY_RUN=1 bash skim2/submit_jobs.sh
```

The release is staged. Set `CHECKPOINT_URI` to a private Hugging Face bucket directory containing `model.safetensors`, `SHA256SUMS` and the runtime files. After publication, use `REVISION` with the full 40-character Hub commit instead. The runner pins SHA-256 manifest `b067f688428e6529d323da2e61cb9b991d16d82e164dd46d93a576641f83266a` for both routes.

The next command incurs H200 charges. It submits one ASR job for all nine splits and then uses the standard BF16 VoiceCodeBench grader. With `ONLY_DATASETS=voxpopuli_cleaned_aa` it evaluates only VoxPopuli and skips the grader.

```bash
RESULTS_BUCKET=owner/bucket bash skim2/submit_jobs.sh
```

We used `ghcr.io/astral-sh/uv:python3.12-bookworm` and the pinned dependencies in [requirements.txt](requirements.txt). The launcher injects this checkout’s runner and normalizer. To use the existing Transformers evaluation Space as the base image, set `SPACE=hf-audio/open-asr-leaderboard-transformers`. The job installs the same Python environment with uv.

## Protocol

- Use one checkpoint. Reconstruct the 664 NF4 matrices once in BF16 on the GPU. This trades inference memory for throughput. Keep the remaining model components at their saved precision.
- Set English and verbatim explicitly, with clean mode for SPGISpeech. The processor splits recordings at low-energy boundaries in windows of up to 35 seconds. Join the selected texts in order.
- Decode greedily, then sample 12 drafts at temperature 0.8 when there are at least four normalized words and mean token entropy reaches 0.24940256178379056. Use one vote per sample plus one for greedy. Minimize expected word error over normalized candidates and retain the selected raw string. The decoder reuses encoder states. Every generation has a 448-token cap. Seed 42 is reset per sampling call. Changes in batch composition or kernels may change sampled output.
- Warm up on four fixed batches of synthetic audio. Sort by duration within blocks of 2,000 input rows. In addition to per-split batch limits, cap a batch at an estimated 20,480 padded audio seconds. Sample up to 64 routed chunks per call, or 768 drafts.
- Time waveform processing from the prepared 16 kHz mono arrays, including feature extraction, all model passes, text decoding, voting and chunk joining. Synchronize CUDA on both sides of the timer. Exclude model loading and reconstruction, warmup, file decoding, resampling, sorting, results I/O and scoring. Word alignment is disabled.
- Use the repository’s English scorer, including compound merging and Earnings22 session assembly. Average WER equally across the seven core sets and pool audio and inference times over those same sets for RTFx. Report URGENT24 Clean and VoiceCodeBench separately.

## Private results

The results folder contains raw JSONL manifests in input order, aggregate metrics and compressed candidate files. Each candidate file is a gzip-compressed JSON array in manifest order. Each element contains one or more chunks with the greedy text, mean entropy, selected text (`original`) and a list of zero or twelve sampled strings. Set `SAVE_CANDIDATES=0` to omit this optional output. Keep the files and local downloads private.

For VoiceCodeBench the repository helpers also produce the entity-match report, judge cache and summary. The model receives no reference text, task context or hints about the dataset.

## Public H200 results

Across the seven core splits, Skim 2.0 scored **4.3928% mean WER** and **966.89× pooled RTFx**. WER is the arithmetic mean of the seven corpus error rates. RTFx is total audio duration divided by total timed inference. The last two rows are excluded from both measures.

VoiceCodeBench entity match (CTEM) was **87.85%** (1,302 of 1,482 entities on 300 recordings), graded with the leaderboard’s pinned BF16 Qwen3.8-27B judge.

| Split | WER (%) | RTFx |
| --- | ---: | ---: |
| AMI | 6.4859 | 498.87 |
| Earnings22 | 4.1764 | 650.55 |
| GigaSpeech | 7.1103 | 934.58 |
| SPGISpeech | 1.9959 | 1,126.53 |
| URGENT24 | 6.8860 | 478.15 |
| Monsoon | 2.7625 | 811.93 |
| VoxPopuli | 1.3329 | 550.50 |
| **Core** | **4.3928** | **966.89** |
| URGENT24 Clean (extra) | 3.8878 | 486.60 |
| VoiceCodeBench (extra) | 6.5874 | 692.92 |

We used [this revision of the scorer](https://github.com/huggingface/open_asr_leaderboard/tree/7696cace212dd1f0ae15122b43016a3df4370794). The same frozen weights and runtime were used on all splits. After an interruption, we evaluated the two remaining splits (SPGISpeech and Earnings22) and resumed entity grading from its saved cache. Replaying the recorded drafts reproduced all 71,628 chunk selections. The greedy first pass on the same seven core splits scored 4.4231% mean WER. MBR prevented 119 word errors in total.

These are public development results. We previously compared greedy decoding, the original MBR vote and an alternative vote on the seven core sets. We retained the original rule.
