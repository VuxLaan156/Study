"""Score pretrained_comparison_500.json with SacreBLEU 2.6.0 and generate Markdown report."""
import json
import sys
from pathlib import Path
from sacrebleu.metrics import BLEU, CHRF

sys.stdout.reconfigure(encoding="utf-8")

EVAL_DIR = Path(__file__).resolve().parent / "evaluation"
RAW_PATH = EVAL_DIR / "pretrained_comparison_500.json"
SUMMARY_JSON = EVAL_DIR / "pretrained_comparison_summary.json"
SUMMARY_MD = EVAL_DIR / "pretrained_comparison_500.md"


def has_repeated_trigram_3x(sentence: str) -> bool:
    t = sentence.split()
    return any(t[i : i + 3] * 3 == t[i : i + 9] for i in range(len(t) - 8))


def main():
    data = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    records = data["records"]
    refs = [r["reference"] for r in records]
    bleu_m = BLEU(tokenize="13a")
    chrf_m = CHRF()

    summary = {k: v for k, v in data.items() if k != "records"}
    for key in ("custom_ep60", "pretrained_opus_mt"):
        preds = [r[key] for r in records]
        m = summary["models"][key]
        m["bleu"] = bleu_m.corpus_score(preds, [refs]).score
        m["bleu_signature"] = str(bleu_m.get_signature())
        m["chrf2"] = chrf_m.corpus_score(preds, [refs]).score
        m["chrf2_signature"] = str(chrf_m.get_signature())
        m["repeated_trigram_3x"] = sum(map(has_repeated_trigram_3x, preds))
        m["empty_predictions"] = sum(not p.strip() for p in preds)

    # Compute sentence-level chrF2 gaps to surface manual inspection cases.
    diffs = []
    for r in records:
        s_custom = chrf_m.sentence_score(r["custom_ep60"], [r["reference"]]).score
        s_pre = chrf_m.sentence_score(r["pretrained_opus_mt"], [r["reference"]]).score
        diffs.append((s_pre - s_custom, s_custom, s_pre, r))
    diffs.sort(key=lambda x: x[0], reverse=True)
    top_pre_wins = diffs[:3]
    top_custom_wins = diffs[-3:][::-1]

    summary["discrepancy_examples"] = {
        "pretrained_ahead": [
            {"index": r["index"], "custom_chrf2": round(sc, 2), "pretrained_chrf2": round(sp, 2),
             "english": r["english"], "reference": r["reference"],
             "custom_ep60": r["custom_ep60"], "pretrained_opus_mt": r["pretrained_opus_mt"]}
            for _, sc, sp, r in top_pre_wins
        ],
        "custom_ahead": [
            {"index": r["index"], "custom_chrf2": round(sc, 2), "pretrained_chrf2": round(sp, 2),
             "english": r["english"], "reference": r["reference"],
             "custom_ep60": r["custom_ep60"], "pretrained_opus_mt": r["pretrained_opus_mt"]}
            for _, sc, sp, r in top_custom_wins
        ],
    }

    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    c = summary["models"]["custom_ep60"]
    p = summary["models"]["pretrained_opus_mt"]
    size_ratio = p["parameters"] / c["parameters"]

    lines = [
        "# Pretrained Baseline Comparison (`5.06M Custom Transformer` vs. `Helsinki-NLP/opus-mt-en-vi`)",
        "",
        f"- **Evaluation split:** {summary['samples']} held-out test pairs (`seed = {summary['seed']}`, drawn from {summary['available_test_pairs']:,} test pairs)",
        f"- **Decoding & Hardware:** Greedy (`num_beams = 1`), `batch_size = {summary['batch_size']}`, `max_new_tokens = {summary['max_new_tokens']}`, `{summary['device']}`, PyTorch `{summary['torch_version']}`, Transformers `{summary['transformers_version']}`",
        f"- **SacreBLEU signatures:** BLEU `{c['bleu_signature']}` · chrF2 `{c['chrf2_signature']}`",
        f"- **Pretrained version:** `{p['name']}` (`{p['architecture']}`, commit `{p.get('commit_hash')}`, vocab `{p['vocab_size']:,}`, raw English text input without language prefix)",
        "",
        "## Comparison Table",
        "",
        "| Model | Parameters | Size Ratio | chrF2 | BLEU | ms/sent | sent/s | Rep3x | Empty |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Custom Transformer (1M ep 60)** | {c['parameters']:,} | 1.0× | **{c['chrf2']:.2f}** | **{c['bleu']:.2f}** | {c['ms_per_sentence']:.2f} | {c['sentences_per_second']:.1f} | {c['repeated_trigram_3x']} | {c['empty_predictions']} |",
        f"| **`{p['name']}`** | {p['parameters']:,} | {size_ratio:.1f}× | **{p['chrf2']:.2f}** | **{p['bleu']:.2f}** | {p['ms_per_sentence']:.2f} | {p['sentences_per_second']:.1f} | {p['repeated_trigram_3x']} | {p['empty_predictions']} |",
        "",
        "## Large-Discrepancy Examples (Manual Inspection)",
        "",
        "### Where Pretrained `opus-mt-en-vi` Scores Higher",
    ]
    for item in summary["discrepancy_examples"]["pretrained_ahead"]:
        lines += [
            f"- **ID {item['index']}** (`custom {item['custom_chrf2']}` vs `opus-mt {item['pretrained_chrf2']}` chrF2):",
            f"  - EN: {item['english']}",
            f"  - REF: {item['reference']}",
            f"  - Custom ep60: {item['custom_ep60']}",
            f"  - opus-mt-en-vi: {item['pretrained_opus_mt']}",
        ]
    lines += ["", "### Where Custom `5.06M ep60` Scores Higher"]
    for item in summary["discrepancy_examples"]["custom_ahead"]:
        lines += [
            f"- **ID {item['index']}** (`custom {item['custom_chrf2']}` vs `opus-mt {item['pretrained_chrf2']}` chrF2):",
            f"  - EN: {item['english']}",
            f"  - REF: {item['reference']}",
            f"  - Custom ep60: {item['custom_ep60']}",
            f"  - opus-mt-en-vi: {item['pretrained_opus_mt']}",
        ]

    md = "\n".join(lines) + "\n"
    SUMMARY_MD.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
