import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from tqdm.auto import tqdm
from datapreprocessing import ByteBPETokenizer, TranslationCollator
from model import Translator


ROOT = Path(__file__).resolve().parent

def run_epoch(model, loader, device, optimizer=None, log_every=100):
    training = optimizer is not None
    model.train(training)
    total_loss = total_tokens = steps = 0
    start = time.monotonic()
    with torch.set_grad_enabled(training), tqdm(
        loader, desc='Training' if training else 'Validation',
        unit='batch', dynamic_ncols=True,
    ) as progress:
        for steps, batch in enumerate(progress, 1):
            source = batch['input_ids'].to(device, non_blocking=True)
            target = batch['decoder_input_ids'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            if source.size(1) > model.src_pos.num_embeddings or target.size(1) > model.tgt_pos.num_embeddings:
                raise ValueError('Batch length exceeds model positional capacity')
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(source, target)
            token_count = (labels != -100).sum()
            loss_sum = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                ignore_index=-100, reduction='sum')
            loss = loss_sum / token_count
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at batch {steps}')
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            total_loss += loss_sum.detach().item()
            total_tokens += token_count.item()
            if steps == 1 or steps % log_every == 0 or steps == len(loader):
                progress.set_postfix(
                    loss=f'{total_loss / total_tokens:.4f}',
                    tokens_per_s=f'{total_tokens / max(time.monotonic() - start, 0.001):.0f}',
                )
    if total_tokens == 0:
        raise ValueError('No target tokens available in this split')
    return {'loss': total_loss / total_tokens, 'tokens': total_tokens, 'steps': steps}


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'processed_data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'checkpoints')
    parser.add_argument('--epochs', type=int, default=15, help='Total epochs including resumed epochs')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--dim-model', type=int, default=128)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0, or mps')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-every', type=int, default=100,
                        help='Update progress bar loss and throughput every N batches')
    parser.add_argument('--train-samples', type=int, default=100_000,
                        help='Number of seeded random training pairs (default: 100000)')
    parser.add_argument('--val-samples', type=int, help='Use a seeded random validation subset')
    parser.add_argument('--resume', type=Path, help='Resume an epoch-end checkpoint')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    for name in ('epochs', 'batch_size', 'dim_model', 'log_every'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    if args.dim_model % 4 or args.num_workers < 0:
        raise ValueError('dim_model must be divisible by 4; num_workers must be nonnegative')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError('learning_rate must be positive and finite')
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError('weight_decay must be nonnegative and finite')
    for value in (args.train_samples, args.val_samples):
        if value is not None and value < 1:
            raise ValueError('Sample limits must be positive')
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    from datasets import load_from_disk
    data_dir = args.data_dir.resolve()
    tokenizer_path = data_dir / 'tokenizer.json'
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    dataset = load_from_disk(str(data_dir / 'dataset'))

    data_identity = {name: dataset[name]._fingerprint for name in ('train', 'validation')}
    subsets = []
    for name, limit in (('train', args.train_samples), ('validation', args.val_samples)):
        split = dataset[name]
        if limit is not None and limit < len(split):
            indices = random.Random(args.seed).sample(range(len(split)), limit)
            split = split.select(indices)
        if len(split) == 0:
            raise ValueError(f'{name} split is empty')
        subsets.append(split)

    config = {'src_vocab': len(tokenizer.vocab), 'tgt_vocab': len(tokenizer.vocab),
              'pad_idx': tokenizer.pad_id, 'dim_model': args.dim_model}
    model = Translator(**config).to(device)
    report_path = data_dir / 'preprocessing_report.json'
    if report_path.exists():
        maximum = json.loads(report_path.read_text(encoding='utf-8'))['max_length']
        if maximum > min(model.src_pos.num_embeddings, model.tgt_pos.num_embeddings):
            raise ValueError('Preprocessing maximum length exceeds model positional capacity')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    collator = TranslationCollator(pad_id=tokenizer.pad_id)
    common = {'batch_size': args.batch_size, 'collate_fn': collator,
              'num_workers': args.num_workers, 'pin_memory': device.type == 'cuda'}
    train_loader = DataLoader(subsets[0], shuffle=True, generator=generator, **common)
    val_loader = DataLoader(subsets[1], shuffle=False, **common)
    start_epoch, global_step, best_loss = 0, 0, float('inf')
    run_settings = {'batch_size': args.batch_size, 'seed': args.seed,
                    'train_samples': args.train_samples, 'val_samples': args.val_samples}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        if checkpoint['model_config'] != config or checkpoint['tokenizer_sha256'] != tokenizer_hash:
            raise ValueError('Checkpoint model configuration or tokenizer differs from this run')
        if checkpoint['data_identity'] != data_identity or checkpoint['run_settings'] != run_settings:
            raise ValueError('Resume requires the same dataset, seed, batch size and sample limits')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        global_step = checkpoint['global_step']
        best_loss = checkpoint['best_val_loss']
        torch.set_rng_state(checkpoint['torch_rng_state'])
        generator.set_state(checkpoint['loader_rng_state'])
        if device.type == 'cuda' and checkpoint.get('cuda_rng_state') is not None:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])
        print('Resumed optimizer settings from checkpoint (including learning rate).')
    if start_epoch >= args.epochs:
        print(f'Already completed {start_epoch} epochs; increase --epochs to continue.')
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(args.output_dir.iterdir()):
        raise ValueError('Choose an empty output directory or use --resume')
    tokenizer.save(args.output_dir / 'tokenizer.json')
    print(f'Device: {device}; train pairs: {len(subsets[0]):,}; validation pairs: {len(subsets[1]):,}', flush=True)
    print(f'Vocabulary: {len(tokenizer.vocab)}; parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        print(f'Epoch {epoch}/{args.epochs}', flush=True)
        train_metrics = run_epoch(model, train_loader, device, optimizer, args.log_every)
        val_metrics = run_epoch(model, val_loader, device)
        global_step += train_metrics['steps']
        improved = val_metrics['loss'] < best_loss
        best_loss = min(best_loss, val_metrics['loss'])
        metrics = {'epoch': epoch, 'global_step': global_step,
                   'train_loss': train_metrics['loss'], 'val_loss': val_metrics['loss']}
        print(json.dumps(metrics), flush=True)
        checkpoint = {'epoch': epoch, 'global_step': global_step, 'best_val_loss': best_loss,
                      'model_state_dict': model.state_dict(),
                      'optimizer_state_dict': optimizer.state_dict(), 'model_config': config,
                      'tokenizer_sha256': tokenizer_hash, 'data_identity': data_identity,
                      'run_settings': run_settings, 'metrics': metrics,
                      'torch_rng_state': torch.get_rng_state(),
                      'loader_rng_state': generator.get_state(),
                      'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        save_checkpoint(args.output_dir / 'last.pt', checkpoint)
        if improved:
            save_checkpoint(args.output_dir / 'best.pt', checkpoint)
        with (args.output_dir / 'history.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(metrics) + '\n')
    print(f'Checkpoints saved to {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
