
import argparse
import html
import json
import math
from pathlib import Path
import re
import unicodedata

SPECIAL_TOKENS = ['<pad>', '<unk>', '<bos>', '<eos>']


def clean_text(text):
    if not isinstance(text, str):
        return ''
    text = re.sub(r'<[^>]+>', ' ', html.unescape(text))
    return unicodedata.normalize('NFC', re.sub(r'\s+', ' ', text)).strip()


def clean_batch(batch):
    return {key: [clean_text(text) for text in batch[key]]
            for key in ('English', 'Vietnamese')}


def valid_pair(example):
    return bool(example['English']) and bool(example['Vietnamese'])


def get_dataset():
    from datasets import load_dataset
    dataset = load_dataset('KietReal/Vietnamese-English-translation')
    return tuple(dataset[name] for name in ('train', 'validation', 'test'))


class ByteBPETokenizer:
    """Compatibility wrapper around the optimized Hugging Face tokenizer."""
    pad_id, unk_id, bos_id, eos_id = range(4)

    def __init__(self, backend=None):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        self.backend = backend if backend is not None else Tokenizer(
            models.BPE(unk_token='<unk>'))
        if backend is None:
            self.backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            self.backend.decoder = decoders.ByteLevel()
        self.backend.encode_special_tokens = True

    @property
    def vocab(self):
        return self.backend.get_vocab()

    def train(self, texts, vocab_size=512, length=None):
        from tokenizers import pre_tokenizers, trainers
        if vocab_size < 260:
            raise ValueError('vocab_size must be at least 260')
        self.__init__()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=SPECIAL_TOKENS, show_progress=True)
        seen = False

        def batches():
            nonlocal seen
            for item in texts:
                batch = [item] if isinstance(item, str) else item
                cleaned = [clean_text(text) for text in batch]
                cleaned = [text for text in cleaned if text]
                if cleaned:
                    seen = True
                    yield cleaned

        self.backend.train_from_iterator(batches(), trainer=trainer, length=length)
        if not seen:
            raise ValueError('Cannot train on empty text')
        return self

    def encode_batch(self, texts):
        return [encoded.ids for encoded in self.backend.encode_batch(
            [clean_text(text) for text in texts], add_special_tokens=False)]

    def encode(self, text):
        return self.encode_batch([text])[0]

    def decode(self, ids):
        return self.backend.decode(list(ids), skip_special_tokens=True)

    def save(self, path):
        self.backend.save(str(path))

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer
        backend = Tokenizer.from_file(str(path))
        if [backend.token_to_id(token) for token in SPECIAL_TOKENS] != list(range(4)):
            raise ValueError('Tokenizer special token IDs must be 0, 1, 2, 3')
        # Padding and shifting are owned by the pipeline and collator.
        backend.no_padding()
        backend.no_truncation()
        return cls(backend)


def training_texts(train_data, batch_size=1000):
    for batch in train_data.select_columns(['English', 'Vietnamese']).iter(batch_size):
        yield batch['English'] + batch['Vietnamese']


def length_summary(lengths):
    values = sorted(lengths)
    if not values:
        raise ValueError('No training pairs remain after cleaning')
    return {'count': len(values), 'min': values[0], 'max': values[-1],
            'p95': values[math.ceil(0.95 * len(values)) - 1],
            'p99': values[math.ceil(0.99 * len(values)) - 1]}


def encode_batch(batch, tokenizer):
    source = tokenizer.encode_batch(batch['English'])
    target = tokenizer.encode_batch(batch['Vietnamese'])
    return {'input_ids': [ids + [tokenizer.eos_id] for ids in source],
            'decoder_input_ids': [[tokenizer.bos_id] + ids for ids in target],
            'labels': [ids + [tokenizer.eos_id] for ids in target]}


def encode_pair(example, tokenizer):
    encoded = encode_batch({key: [example[key]] for key in ('English', 'Vietnamese')},
                           tokenizer)
    return {key: values[0] for key, values in encoded.items()}


class TranslationCollator:
    """Create tensors with 1 for real tokens and 0 for padding in masks."""
    def __init__(self, pad_id=0, label_pad_id=-100):
        self.pad_id = pad_id
        self.label_pad_id = label_pad_id

    def __call__(self, examples):
        import torch
        if not examples:
            raise ValueError('Cannot collate an empty batch')
        batch = {}
        for key in ('input_ids', 'decoder_input_ids', 'labels'):
            width = max(len(example[key]) for example in examples)
            padding = self.label_pad_id if key == 'labels' else self.pad_id
            batch[key] = torch.tensor([
                example[key] + [padding] * (width - len(example[key]))
                for example in examples], dtype=torch.long)
        batch['attention_mask'] = (batch['input_ids'] != self.pad_id).long()
        batch['decoder_attention_mask'] = (batch['decoder_input_ids'] != self.pad_id).long()
        return batch


def preprocess(output_dir, vocab_size=8000, max_length=None, length_cap=512, batch_size=1000):
    from datasets import DatasetDict
    if length_cap < 2 or (max_length is not None and max_length < 2):
        raise ValueError('Sequence limits must be at least 2')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Choose an empty output directory to avoid overwriting artifacts')
    raw = get_dataset()
    cleaned = {}
    report = {'dataset': 'KietReal/Vietnamese-English-translation', 'splits': {}}
    for name, data in zip(('train', 'validation', 'test'), raw):
        cleaned[name] = data.map(clean_batch, batched=True, batch_size=batch_size).filter(valid_pair)
        report['splits'][name] = {'original': len(data), 'cleaned': len(cleaned[name])}
    tokenizer = ByteBPETokenizer().train(
        training_texts(cleaned['train'], batch_size), vocab_size, length=2 * len(cleaned['train']))
    encoded = DatasetDict({
        name: data.map(lambda batch: encode_batch(batch, tokenizer), batched=True,
                       batch_size=batch_size, remove_columns=data.column_names)
        for name, data in cleaned.items()})
    source_stats = length_summary([len(ids) for ids in encoded['train']['input_ids']])
    target_stats = length_summary([len(ids) for ids in encoded['train']['labels']])
    chosen_length = max_length if max_length is not None else min(
        length_cap, max(source_stats['p99'], target_stats['p99']))
    report.update({'tokenizer_backend': 'huggingface_tokenizers_bytelevel_bpe',
                   'batch_size': batch_size, 'vocab_size': len(tokenizer.vocab), 'max_length': chosen_length,
                   'train_source_lengths': source_stats, 'train_target_lengths': target_stats,
                   'length_policy': 'drop pairs exceeding max_length on either side',
                   'label_pad_id': -100})
    for name in encoded:
        before = len(encoded[name])
        encoded[name] = encoded[name].filter(lambda row:
            len(row['input_ids']) <= chosen_length and len(row['labels']) <= chosen_length)
        report['splits'][name].update({'saved': len(encoded[name]),
                                       'dropped_for_length': before - len(encoded[name])})
    if not len(encoded['train']):
        raise ValueError('Length limit removed every training pair; increase max_length')
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_dir / 'tokenizer.json')
    encoded.save_to_disk(str(output_dir / 'dataset'))
    (output_dir / 'preprocessing_report.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return encoded, tokenizer, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'processed_data')
    parser.add_argument('--vocab-size', type=int, default=8000)
    parser.add_argument('--max-length', type=int)
    parser.add_argument('--length-cap', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=1000)
    args = parser.parse_args()
    preprocess(args.output_dir, args.vocab_size, args.max_length, args.length_cap, args.batch_size)


if __name__ == '__main__':
    main()
