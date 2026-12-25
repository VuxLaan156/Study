"""Benchmark greedy decoding vs beam search (k=1, 3, 5) on validation pairs.

Uses the exact same checkpoint, tokenizer, max_new_tokens, and device for all
beam widths, verifies k=1 exact equivalence with test.translate, synchronizes
CUDA around per-sentence latency measurements, and outputs a JSON artifact ready
for SacreBLEU scoring.
"""
import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parent
TRAINING_SRC = ROOT.parent / "src"
sys.path.insert(0, str(TRAINING_SRC))

from datapreprocessing import ByteBPETokenizer  # noqa: E402
from model import Translator  # noqa: E402
from test import translate as greedy_reference_translate  # noqa: E402


def length_norm(length: int, alpha: float) -> float:
    if alpha == 0.0:
        return 1.0
    return ((5.0 + length) / 6.0) ** alpha


@torch.inference_mode()
def beam_search_translate(
    model: Translator,
    source_ids: list[int],
    tokenizer: ByteBPETokenizer,
    device: torch.device,
    beam_size: int = 1,
    max_new_tokens: int = 256,
    length_penalty: float = 0.6,
):
    """Beam search decoding using only source tokens and generated prefix tokens.

    Returns (decoded_text, ended_with_eos, generated_token_count).
    When beam_size == 1 and length_penalty == 0.0, this matches greedy decoding.
    """
    if beam_size < 1:
        raise ValueError("beam_size must be >= 1")
    if len(source_ids) > model.src_pos.num_embeddings:
        raise ValueError("English input exceeds the model positional capacity")

    model.eval()
    source = torch.tensor([source_ids], dtype=torch.long, device=device)
    source_padding = source.eq(tokenizer.pad_id)
    memory = model.transformer.encoder(
        model.add_positions(source, model.src_emb, model.src_pos),
        src_key_padding_mask=source_padding,
    )

    limit = min(max_new_tokens, model.tgt_pos.num_embeddings)
    vocab_size = len(tokenizer.vocab)

    # Precompute causal mask once up to limit + 1.
    causal_full = torch.ones(limit + 1, limit + 1, dtype=torch.bool, device=device).triu(1)

    # Active beams: tensor [B, step_len], cumulative log-probs [B].
    seqs = torch.full((1, 1), tokenizer.bos_id, dtype=torch.long, device=device)
    scores = torch.zeros(1, dtype=torch.float32, device=device)
    completed: list[tuple[float, float, list[int]]] = []  # (norm_score, raw_score, token_ids)

    for step in range(1, limit + 1):
        cur_k = seqs.size(0)
        mem_exp = memory.expand(cur_k, -1, -1)
        pad_exp = source_padding.expand(cur_k, -1)
        states = model.transformer.decoder(
            model.add_positions(seqs, model.tgt_emb, model.tgt_pos),
            mem_exp,
            tgt_mask=causal_full[:step, :step],
            memory_key_padding_mask=pad_exp,
        )
        logits = model.output(states[:, -1, :])
        logits[:, [tokenizer.pad_id, tokenizer.bos_id]] = -torch.inf
        log_probs = F.log_softmax(logits, dim=-1)  # [cur_k, vocab]

        cand_scores = scores.unsqueeze(1) + log_probs  # [cur_k, vocab]
        flat_scores = cand_scores.reshape(-1)

        # Pull up to 2 * beam_size candidates so EOS completions don't starve live beams.
        top_n = min(flat_scores.numel(), max(beam_size * 2, beam_size))
        top_vals, top_idx = torch.topk(flat_scores, k=top_n)
        beam_indices = top_idx // vocab_size
        token_indices = top_idx % vocab_size

        next_seqs = []
        next_scores = []
        for rank, (val, b_idx, tok_id) in enumerate(
            zip(top_vals.tolist(), beam_indices.tolist(), token_indices.tolist())
        ):
            prefix = seqs[b_idx].tolist()
            new_seq = prefix + [tok_id]
            if tok_id == tokenizer.eos_id:
                if rank < beam_size:
                    gen_len = len(new_seq) - 1  # excludes BOS, includes EOS
                    norm = val / length_norm(gen_len, length_penalty)
                    completed.append((norm, val, new_seq))
            else:
                if len(next_seqs) < beam_size:
                    next_seqs.append(new_seq)
                    next_scores.append(val)
            if beam_size == 1 and (completed or next_seqs):
                break
            if len(next_seqs) == beam_size and rank >= beam_size - 1:
                break

        if not next_seqs:
            break
        if beam_size == 1 and completed:
            break

        seqs = torch.tensor(next_seqs, dtype=torch.long, device=device)
        scores = torch.tensor(next_scores, dtype=torch.float32, device=device)

        # Standard beam-search early stopping once beam_size hypotheses finish.
        if len(completed) >= beam_size:
            break

    if completed:
        completed.sort(key=lambda item: item[0], reverse=True)
        best_seq = completed[0][2]
        ended = True
    else:
        # Pick best unfinished sequence using the same length normalization.
        gen_len = seqs.size(1) - 1
        norm_scores = scores / length_norm(gen_len, length_penalty)
        best_idx = int(torch.argmax(norm_scores).item())
        best_seq = seqs[best_idx].tolist()
        ended = False

    gen_tokens = len(best_seq) - 1  # exclude BOS; no padding exists
    return tokenizer.decode(best_seq), ended, gen_tokens


def has_repeated_trigram_3x(sentence: str) -> bool:
    tokens = sentence.split()
    return any(tokens[i : i + 3] * 3 == tokens[i : i + 9] for i in range(len(tokens) - 8))


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def sync_device(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=TRAINING_SRC / "checkpoints/best.pt")
    parser.add_argument("--data-dir", type=Path, default=TRAINING_SRC / "processed_data")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--verify-n", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evaluation/beam_vs_greedy_val.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = args.data_dir / "tokenizer.json"
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert checkpoint["tokenizer_sha256"] == tok_sha, "Tokenizer SHA-256 mismatch"
    tokenizer = ByteBPETokenizer.load(tok_path)

    model = Translator(**checkpoint["model_config"])
    state = {k.removeprefix("module."): v for k, v in checkpoint["model_state_dict"].items()}
    model.load_state_dict(state)
    model.to(device).eval()

    val_ds = load_from_disk(str(args.data_dir / "dataset"))["validation"]
    rng = random.Random(args.seed)
    indices = sorted(rng.sample(range(len(val_ds)), args.samples))
    rows = [val_ds[i] for i in indices]

    # 1. Verify beam_size=1 (alpha=0.0) matches reference greedy decode exactly.
    verify_mismatches = 0
    for r in rows[: args.verify_n]:
        ref_pred, ref_ended = greedy_reference_translate(
            model, r["input_ids"], tokenizer, device, max_new_tokens=args.max_new_tokens
        )
        beam1_pred, beam1_ended, _ = beam_search_translate(
            model, r["input_ids"], tokenizer, device,
            beam_size=1, max_new_tokens=args.max_new_tokens, length_penalty=0.0,
        )
        if ref_pred != beam1_pred or ref_ended != beam1_ended:
            verify_mismatches += 1
    assert verify_mismatches == 0, f"k=1 differed from greedy in {verify_mismatches}/{args.verify_n} pairs"
    print(f"Verified beam_size=1 (alpha=0.0) == greedy_translate on {args.verify_n}/{args.verify_n} pairs.", flush=True)

    configs = [
        {"name": "greedy_k1", "beam_size": 1, "length_penalty": 0.0},
        {"name": "beam_k3", "beam_size": 3, "length_penalty": args.length_penalty},
        {"name": "beam_k5", "beam_size": 5, "length_penalty": args.length_penalty},
    ]

    meta = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_global_step": checkpoint["global_step"],
        "checkpoint_val_loss": checkpoint["best_val_loss"],
        "tokenizer_sha256": tok_sha,
        "split": "validation",
        "available_validation_pairs": len(val_ds),
        "samples": args.samples,
        "seed": args.seed,
        "indices": indices,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": 1,
        "warmup_sentences": args.warmup,
        "k1_equals_greedy_verified": args.verify_n,
        "torch_version": str(torch.__version__),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "results": {},
    }

    references = [
        tokenizer.decode([x for x in r["labels"] if x != -100])
        for r in rows
    ]
    english_inputs = [tokenizer.decode(r["input_ids"]) for r in rows]

    # Warmup all configs before timed interleaved measurement.
    for cfg in configs:
        for r in rows[: args.warmup]:
            beam_search_translate(
                model, r["input_ids"], tokenizer, device,
                beam_size=cfg["beam_size"], max_new_tokens=args.max_new_tokens,
                length_penalty=cfg["length_penalty"],
            )
    sync_device(device)

    per_cfg = {
        cfg["name"]: {
            "latencies_ms": [],
            "predictions": [],
            "total_tokens": 0,
            "length_limit_count": 0,
        }
        for cfg in configs
    }

    # Interleave k=1, 3, 5 per sentence (rotating order) to eliminate laptop GPU clock/thermal drift.
    for idx_pos, r in enumerate(rows):
        rot = idx_pos % len(configs)
        ordered_cfgs = configs[rot:] + configs[:rot]
        for cfg in ordered_cfgs:
            name = cfg["name"]
            sync_device(device)
            t0 = time.perf_counter()
            pred, ended, n_toks = beam_search_translate(
                model, r["input_ids"], tokenizer, device,
                beam_size=cfg["beam_size"], max_new_tokens=args.max_new_tokens,
                length_penalty=cfg["length_penalty"],
            )
            sync_device(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            bucket = per_cfg[name]
            bucket["latencies_ms"].append(dt_ms)
            bucket["predictions"].append(pred)
            bucket["total_tokens"] += n_toks
            if not ended:
                bucket["length_limit_count"] += 1
        done_n = idx_pos + 1
        if done_n % 100 == 0 or done_n == len(rows):
            summary_line = " | ".join(
                f"{c['name']}: med={statistics.median(per_cfg[c['name']]['latencies_ms']):.1f}ms"
                for c in configs
            )
            print(f"[{done_n}/{len(rows)}] {summary_line}", flush=True)

    meta["timing_protocol"] = "interleaved_rotated_per_sentence_early_stopping"
    for cfg in configs:
        name = cfg["name"]
        bucket = per_cfg[name]
        latencies_ms = bucket["latencies_ms"]
        predictions = bucket["predictions"]
        total_tokens = bucket["total_tokens"]
        total_s = sum(latencies_ms) / 1000.0
        meta["results"][name] = {
            "beam_size": cfg["beam_size"],
            "length_penalty": cfg["length_penalty"],
            "total_seconds": total_s,
            "total_output_tokens": total_tokens,
            "avg_output_tokens": total_tokens / len(rows),
            "tokens_per_second": total_tokens / total_s,
            "latency_ms_median": statistics.median(latencies_ms),
            "latency_ms_mean": statistics.mean(latencies_ms),
            "latency_ms_p95": percentile(latencies_ms, 95),
            "length_limit_count": bucket["length_limit_count"],
            "repeated_trigram_3x": sum(map(has_repeated_trigram_3x, predictions)),
            "empty_predictions": sum(not p.strip() for p in predictions),
            "predictions": [
                {
                    "index": indices[i],
                    "english": english_inputs[i],
                    "reference": references[i],
                    "prediction": predictions[i],
                    "latency_ms": round(latencies_ms[i], 3),
                }
                for i in range(len(rows))
            ],
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved raw benchmark results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
