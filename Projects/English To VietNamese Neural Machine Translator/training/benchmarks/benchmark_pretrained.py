"""Benchmark our 5.06M from-scratch Transformer (ep60) against Helsinki-NLP/opus-mt-en-vi.

Runs both models on the exact same 500 held-out test pairs (seed 42), on the
same GPU, batch size 32, greedy decoding, max_new_tokens 256, with CUDA
synchronization and warmup, then saves raw predictions + latency stats for
SacreBLEU 2.6.0 scoring.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import transformers
from datasets import load_from_disk
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
TRAINING_SRC = ROOT.parent / "src"
sys.path.insert(0, str(TRAINING_SRC))

from datapreprocessing import ByteBPETokenizer  # noqa: E402
from model import Translator  # noqa: E402


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def decode_custom_batched(model, tok, input_ids_list, device, batch_size=32, max_new_tokens=256):
    """Exact batched greedy decoding matching decode_full.py."""
    order = sorted(range(len(input_ids_list)), key=lambda i: len(input_ids_list[i]))
    mask = torch.ones(max_new_tokens, max_new_tokens, dtype=torch.bool, device=device).triu(1)
    outputs = [""] * len(input_ids_list)
    ended_flags = [False] * len(input_ids_list)

    for offset in range(0, len(order), batch_size):
        indices = order[offset : offset + batch_size]
        source = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(input_ids_list[i], dtype=torch.long) for i in indices],
            batch_first=True,
            padding_value=tok.pad_id,
        ).to(device)
        pad = source.eq(tok.pad_id)
        mem = model.transformer.encoder(
            model.add_positions(source, model.src_emb, model.src_pos),
            src_key_padding_mask=pad,
        )
        generated = torch.full((len(indices), max_new_tokens + 1), tok.bos_id, device=device)
        live = torch.arange(len(indices), device=device)
        finished = torch.zeros(len(indices), dtype=torch.bool, device=device)
        for step in range(1, max_new_tokens + 1):
            target = generated[live, :step]
            state = model.transformer.decoder(
                model.add_positions(target, model.tgt_emb, model.tgt_pos),
                mem,
                tgt_mask=mask[:step, :step],
                memory_key_padding_mask=pad,
            )
            logits = model.output(state[:, -1])
            logits[:, tok.pad_id] = logits[:, tok.bos_id] = -torch.inf
            token = logits.argmax(-1)
            generated[live, step] = token
            finished[live] |= token.eq(tok.eos_id)
            if step % 16 == 0:
                keep = ~finished[live]
                live = live[keep]
                if not len(live):
                    break
                mem, pad = mem[keep], pad[keep]
        for i, seq in zip(indices, generated.tolist()):
            ended = tok.eos_id in seq
            if ended:
                seq = seq[: seq.index(tok.eos_id) + 1]
            outputs[i] = tok.decode(seq)
            ended_flags[i] = ended
    return outputs, ended_flags


@torch.inference_mode()
def decode_pretrained_batched(model, tok, english_texts, device, batch_size=32, max_new_tokens=256):
    order = sorted(range(len(english_texts)), key=lambda i: len(english_texts[i]))
    outputs = [""] * len(english_texts)
    for offset in range(0, len(order), batch_size):
        indices = order[offset : offset + batch_size]
        batch_texts = [english_texts[i] for i in indices]
        enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
        )
        decoded = tok.batch_decode(gen, skip_special_tokens=True)
        for i, text in zip(indices, decoded):
            outputs[i] = text.strip()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=TRAINING_SRC / "checkpoints/best.pt")
    parser.add_argument("--data-dir", type=Path, default=TRAINING_SRC / "processed_data")
    parser.add_argument("--pretrained", default="Helsinki-NLP/opus-mt-en-vi")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/pretrained_comparison_500.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = args.data_dir / "tokenizer.json"
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck["epoch"] != 60:
        raise ValueError("This comparison reports the epoch-60 model. Supply its checkpoint.")
    assert ck["tokenizer_sha256"] == tok_sha
    custom_tok = ByteBPETokenizer.load(tok_path)

    test_ds = load_from_disk(str(args.data_dir / "dataset/test"))
    indices = sorted(random.Random(args.seed).sample(range(len(test_ds)), args.samples))
    rows = [test_ds[i] for i in indices]
    input_ids_list = [r["input_ids"] for r in rows]
    english_texts = [custom_tok.decode(r["input_ids"]) for r in rows]
    references = [custom_tok.decode([x for x in r["labels"] if x != -100]) for r in rows]

    # 1. Custom 5.06M Transformer (ep60)
    custom_model = Translator(**ck["model_config"])
    custom_model.load_state_dict({k.removeprefix("module."): v for k, v in ck["model_state_dict"].items()})
    custom_model.to(device).eval()
    custom_params = sum(p.numel() for p in custom_model.parameters())

    # Warmup custom
    decode_custom_batched(custom_model, custom_tok, input_ids_list[: args.batch_size], device, args.batch_size, args.max_new_tokens)
    sync(device)
    t0 = time.perf_counter()
    custom_preds, custom_eos = decode_custom_batched(
        custom_model, custom_tok, input_ids_list, device, args.batch_size, args.max_new_tokens
    )
    sync(device)
    custom_elapsed = time.perf_counter() - t0
    print(f"Custom ep60 ({custom_params:,} params): {args.samples} pairs in {custom_elapsed:.2f}s ({custom_elapsed*1000/args.samples:.2f} ms/sent)", flush=True)
    del custom_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Pretrained Helsinki-NLP/opus-mt-en-vi
    print(f"Loading pretrained model: {args.pretrained} ...", flush=True)
    pre_tok = AutoTokenizer.from_pretrained(args.pretrained)
    pre_model = AutoModelForSeq2SeqLM.from_pretrained(args.pretrained).to(device).eval()
    pre_params = sum(p.numel() for p in pre_model.parameters())
    pre_commit = getattr(pre_model.config, "_commit_hash", None)

    # Warmup pretrained
    decode_pretrained_batched(pre_model, pre_tok, english_texts[: args.batch_size], device, args.batch_size, args.max_new_tokens)
    sync(device)
    t1 = time.perf_counter()
    pre_preds = decode_pretrained_batched(
        pre_model, pre_tok, english_texts, device, args.batch_size, args.max_new_tokens
    )
    sync(device)
    pre_elapsed = time.perf_counter() - t1
    print(f"Pretrained {args.pretrained} ({pre_params:,} params): {args.samples} pairs in {pre_elapsed:.2f}s ({pre_elapsed*1000/args.samples:.2f} ms/sent)", flush=True)

    payload = {
        "split": "test",
        "available_test_pairs": len(test_ds),
        "samples": args.samples,
        "seed": args.seed,
        "indices": indices,
        "decoding": "greedy",
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "models": {
            "custom_ep60": {
                "name": "Custom PyTorch Transformer (1M ep 36->60)",
                "checkpoint": args.checkpoint.name,
                "checkpoint_epoch": ck["epoch"],
                "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "parameters": custom_params,
                "vocab_size": len(custom_tok.vocab),
                "input_format": "Byte-level BPE + EOS token",
                "elapsed_seconds": custom_elapsed,
                "ms_per_sentence": custom_elapsed * 1000.0 / args.samples,
                "sentences_per_second": args.samples / custom_elapsed,
                "length_limit_count": sum(not e for e in custom_eos),
            },
            "pretrained_opus_mt": {
                "name": args.pretrained,
                "commit_hash": pre_commit,
                "architecture": pre_model.config.model_type,
                "parameters": pre_params,
                "vocab_size": pre_model.config.vocab_size,
                "input_format": "Raw English text tokenized with Helsinki-NLP SentencePiece tokenizer (no language prefix required for opus-mt-en-vi)",
                "elapsed_seconds": pre_elapsed,
                "ms_per_sentence": pre_elapsed * 1000.0 / args.samples,
                "sentences_per_second": args.samples / pre_elapsed,
            },
        },
        "records": [
            {
                "index": indices[i],
                "english": english_texts[i],
                "reference": references[i],
                "custom_ep60": custom_preds[i],
                "pretrained_opus_mt": pre_preds[i],
            }
            for i in range(args.samples)
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved raw comparison to {args.output}", flush=True)


if __name__ == "__main__":
    main()
