"""Generate translations and evaluate corpus chrF2 on custom pairs or the test split."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch

from datapreprocessing import ByteBPETokenizer, clean_text, encode_pair
from model import Translator


ROOT = Path(__file__).resolve().parent


def score_chrf(predictions, references):
    """Corpus chrF2 (0–100), not the mean of individual sentence scores."""
    from sacrebleu.metrics import CHRF
    if not predictions or len(predictions) != len(references):
        raise ValueError('Predictions and references must be nonempty and aligned')
    metric = CHRF(char_order=6, word_order=0, beta=2,
                  lowercase=False, whitespace=False, eps_smoothing=False)
    score = metric.corpus_score(predictions, [references])
    return {'chrf2': score.score, 'signature': str(metric.get_signature())}


@torch.inference_mode()
def translate(model, source_ids, tokenizer, device, max_new_tokens=256):
    """Greedy decoding uses only English and previously generated target tokens."""
    if len(source_ids) > model.src_pos.num_embeddings:
        raise ValueError('English input exceeds the model positional capacity')
    model.eval()
    source = torch.tensor([source_ids], dtype=torch.long, device=device)
    source_padding = source.eq(tokenizer.pad_id)
    # Encode English once, then reuse the memory for every decoder step.
    memory = model.transformer.encoder(
        model.add_positions(source, model.src_emb, model.src_pos),
        src_key_padding_mask=source_padding,
    )
    generated = [tokenizer.bos_id]
    limit = min(max_new_tokens, model.tgt_pos.num_embeddings)
    for _ in range(limit):
        target = torch.tensor([generated], dtype=torch.long, device=device)
        length = target.size(1)
        causal = torch.ones(length, length, dtype=torch.bool, device=device).triu(1)
        states = model.transformer.decoder(
            model.add_positions(target, model.tgt_emb, model.tgt_pos),
            memory, tgt_mask=causal, memory_key_padding_mask=source_padding,
        )
        logits = model.output(states[:, -1, :])
        logits[:, [tokenizer.pad_id, tokenizer.bos_id]] = -torch.inf
        next_id = logits.argmax(dim=-1).item()
        generated.append(next_id)
        if next_id == tokenizer.eos_id:
            return tokenizer.decode(generated), True
    return tokenizer.decode(generated), False


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints' / 'best.pt')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'processed_data')
    parser.add_argument('--samples', type=int, default=5, help='Number of pairs; 0 evaluates all pairs')
    parser.add_argument('--test-split', action='store_true', help='Evaluate the held-out dataset instead of custom pairs')
    parser.add_argument('--output', type=Path, help='Save metrics, settings, and predictions as JSON')
    parser.add_argument('--quiet', action='store_true', help='Hide individual translations')
    parser.add_argument('--threads', type=int, default=4, help='CPU PyTorch threads')
    parser.add_argument('--custom-data', type=Path, default=ROOT / 'custom_test_data.json',
                        help='JSON list of English and Vietnamese pairs; tests the first --samples in order')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:0')
    args = parser.parse_args(argv)
    if args.samples < 0 or args.max_new_tokens < 1 or args.threads < 1:
        raise ValueError('samples must be nonnegative; max-new-tokens and threads must be positive')
    torch.set_num_threads(args.threads)
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else
                              'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    tokenizer_path = args.data_dir / 'tokenizer.json'
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if checkpoint['tokenizer_sha256'] != digest:
        raise ValueError('Dataset tokenizer does not match the training checkpoint')
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    config = checkpoint['model_config']
    if (config['src_vocab'] != len(tokenizer.vocab)
            or config['tgt_vocab'] != len(tokenizer.vocab)
            or config['pad_idx'] != tokenizer.pad_id):
        raise ValueError('Model vocabulary settings do not match the tokenizer')
    model = Translator(**config)
    # Accept both portable checkpoints and older DataParallel-prefixed weights.
    state = checkpoint['model_state_dict']
    if state and all(key.startswith('module.') for key in state):
        state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    if not args.test_split:
        pairs = json.loads(args.custom_data.read_text(encoding='utf-8-sig'))
        if not isinstance(pairs, list):
            raise ValueError('Custom data must be a JSON list of translation pairs')
        for pair in pairs:
            if not isinstance(pair, dict) or any(
                not isinstance(pair.get(key), str) or not clean_text(pair[key])
                for key in ('English', 'Vietnamese')
            ):
                raise ValueError('Each custom pair needs nonempty English and Vietnamese strings')
        test_data = [encode_pair(pair, tokenizer) for pair in pairs]
        indices = list(range(min(args.samples or len(test_data), len(test_data))))
    else:
        from datasets import load_from_disk
        test_data = load_from_disk(str(args.data_dir / 'dataset'))['test']
        indices = (list(range(len(test_data))) if args.samples == 0 else
                   random.Random(args.seed).sample(
                       range(len(test_data)), min(args.samples, len(test_data))))
    if len(test_data) == 0:
        raise ValueError('The test split is empty')
    print(f'Checkpoint: {args.checkpoint}\nDevice: {device}\nTest examples: {len(indices)}')
    predictions, references, records = [], [], []
    start = time.monotonic()
    for number, index in enumerate(indices, 1):
        row = test_data[index]
        prediction, ended = translate(
            model, row['input_ids'], tokenizer, device, args.max_new_tokens)
        reference_ids = [value for value in row['labels'] if value != -100]
        reference = tokenizer.decode(reference_ids)
        predictions.append(prediction)
        references.append(reference)
        records.append({'index': index, 'english': tokenizer.decode(row['input_ids']),
                        'reference': reference, 'prediction': prediction, 'ended_with_eos': ended})
        if not args.quiet:
            print(f'\nSample {number} ({"test" if args.test_split else "custom"} index {index})')
            print('English:   ', records[-1]['english'])
            print('Reference: ', reference)
            print('Prediction:', prediction)
            if not ended:
                print('Note: generation reached its length limit before EOS.')
        elif number % 10 == 0:
            print(f'Decoded {number}/{len(indices)}', flush=True)
    metrics = score_chrf(predictions, references)
    result = {**metrics, 'samples': len(indices), 'available_pairs': len(test_data),
              'source': 'test' if args.test_split else str(args.custom_data),
              'seed': args.seed, 'checkpoint': str(args.checkpoint.resolve()),
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'checkpoint_epoch': checkpoint['epoch'], 'tokenizer_sha256': digest,
              'decoding': 'greedy', 'max_new_tokens': args.max_new_tokens,
              'device': str(device), 'threads': args.threads,
              'length_limit_count': sum(not record['ended_with_eos'] for record in records),
              'elapsed_seconds': time.monotonic() - start, 'predictions': records}
    print(f"\nCorpus chrF2: {metrics['chrf2']:.4f}\nSignature: {metrics['signature']}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Results saved to {args.output}')


if __name__ == '__main__':
    main()
