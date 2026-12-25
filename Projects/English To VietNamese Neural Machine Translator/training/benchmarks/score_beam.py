"""Score beam_vs_greedy_val.json with SacreBLEU 2.6.0 and write summary artifacts."""
import json
from pathlib import Path
from sacrebleu.metrics import BLEU, CHRF

EVAL_DIR = Path(__file__).resolve().parent / "evaluation"
RAW_PATH = EVAL_DIR / "beam_vs_greedy_val.json"
SUMMARY_JSON = EVAL_DIR / "beam_vs_greedy_summary.json"
SUMMARY_MD = EVAL_DIR / "beam_vs_greedy_val.md"


def main():
    data = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    bleu_metric = BLEU(tokenize="13a")
    chrf_metric = CHRF()

    summary = {k: v for k, v in data.items() if k != "results"}
    summary["results"] = {}

    for name, res in data["results"].items():
        rows = res["predictions"]
        preds = [r["prediction"] for r in rows]
        refs = [r["reference"] for r in rows]
        bleu = bleu_metric.corpus_score(preds, [refs]).score
        chrf2 = chrf_metric.corpus_score(preds, [refs]).score
        res["bleu"] = bleu
        res["bleu_signature"] = str(bleu_metric.get_signature())
        res["chrf2"] = chrf2
        res["chrf2_signature"] = str(chrf_metric.get_signature())
        summary["results"][name] = {k: v for k, v in res.items() if k != "predictions"}

    RAW_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    g = summary["results"]["greedy_k1"]
    b3 = summary["results"]["beam_k3"]
    b5 = summary["results"]["beam_k5"]

    lines = [
        "# Beam Search vs. Greedy Decoding Benchmark",
        "",
        f"- **Checkpoint:** `best.pt` (Epoch {summary['checkpoint_epoch']}, Step {summary['checkpoint_global_step']:,}, `val_loss = {summary['checkpoint_val_loss']:.6f}`)",
        f"- **Validation sample:** {summary['samples']} pairs (seed {summary['seed']}, drawn from {summary['available_validation_pairs']:,} retained validation pairs)",
        f"- **Device & Runtime:** {summary['device']}, PyTorch `{summary['torch_version']}`, `batch_size = 1`, `max_new_tokens = {summary['max_new_tokens']}`, warmup {summary['warmup_sentences']} sentences, CUDA synchronized per sentence",
        f"- **Equivalence check:** `beam_size = 1` (`length_penalty = 0.0`) matched `test.translate` (greedy) on **{summary['k1_equals_greedy_verified']}/{summary['k1_equals_greedy_verified']}** validation pairs.",
        f"- **SacreBLEU signatures:** BLEU `{g['bleu_signature']}` · chrF2 `{g['chrf2_signature']}`",
        "",
        "## Results",
        "",
        "| Decoding | Beam (k) | Length Penalty (α) | chrF2 | BLEU | Median (ms/sent) | Mean (ms/sent) | p95 (ms/sent) | Output tok/s | Avg Tokens | Rep3x | LenCap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, r in [("Greedy", g), ("Beam Search", b3), ("Beam Search", b5)]:
        lines.append(
            f"| {label} | {r['beam_size']} | {r['length_penalty']:.1f} | {r['chrf2']:.2f} | {r['bleu']:.2f} | "
            f"{r['latency_ms_median']:.2f} | {r['latency_ms_mean']:.2f} | {r['latency_ms_p95']:.2f} | "
            f"{r['tokens_per_second']:.1f} | {r['avg_output_tokens']:.1f} | {r['repeated_trigram_3x']} | {r['length_limit_count']} |"
        )

    best_beam = max([b3, b5], key=lambda x: x["chrf2"])
    delta_chrf = best_beam["chrf2"] - g["chrf2"]
    delta_bleu = best_beam["bleu"] - g["bleu"]
    slowdown = best_beam["latency_ms_median"] / g["latency_ms_median"]

    lines += [
        "",
        "## Decision & Trade-off Analysis",
        "",
        f"- Best beam setting by validation chrF2: **k = {best_beam['beam_size']}** (`chrF2 {best_beam['chrf2']:.2f}` vs greedy `{g['chrf2']:.2f}`, delta `{delta_chrf:+.2f}`; `BLEU {best_beam['bleu']:.2f}` vs `{g['bleu']:.2f}`, delta `{delta_bleu:+.2f}`).",
        f"- Median single-sentence latency increased from **{g['latency_ms_median']:.2f} ms** (greedy) to **{best_beam['latency_ms_median']:.2f} ms** (`k = {best_beam['beam_size']}`, **{slowdown:.2f}× slower**), with output throughput shifting from **{g['tokens_per_second']:.1f} tok/s** to **{best_beam['tokens_per_second']:.1f} tok/s**.",
    ]
    if delta_chrf < 0.5:
        lines.append("- **Recommendation:** Keep **greedy decoding** for default serving because beam search adds latency overhead for minimal chrF2 gain on this 5.06M-parameter model.")
    else:
        lines.append(f"- **Recommendation:** Use **beam search (k = {best_beam['beam_size']}, α = {best_beam['length_penalty']:.1f})** when prioritizing translation quality (+{delta_chrf:.2f} chrF2 / +{delta_bleu:.2f} BLEU), or keep **greedy** when prioritizing low-latency interactive serving ({slowdown:.2f}× faster median latency).")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(SUMMARY_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
