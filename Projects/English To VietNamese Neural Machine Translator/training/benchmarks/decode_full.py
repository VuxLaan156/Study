"""Batched equivalent of test.translate for the retained test split."""
import hashlib
import json
import time
from pathlib import Path

import torch
from datasets import load_from_disk
import sys
SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from datapreprocessing import ByteBPETokenizer
from model import Translator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'evaluation'


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    path = SRC / 'checkpoints/best.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    data = SRC / 'processed_data'
    tok_path = data / 'tokenizer.json'
    digest = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    assert digest == checkpoint['tokenizer_sha256']
    tok = ByteBPETokenizer.load(tok_path)
    model = Translator(**checkpoint['model_config'])
    model.load_state_dict({k.removeprefix('module.'): v for k, v in checkpoint['model_state_dict'].items()})
    model.to(device).eval()
    rows = load_from_disk(str(data / 'dataset/test'))[:]
    ids = rows['input_ids']
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    assert len(order) == 24742
    limit = 256
    mask = torch.ones(limit, limit, dtype=torch.bool, device=device).triu(1)
    start = time.monotonic()
    batch = 192
    OUT.mkdir(exist_ok=True)
    meta = dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                checkpoint_epoch=checkpoint['epoch'], tokenizer_sha256=digest,
                source='test', available_pairs=len(ids), decoding='greedy',
                max_new_tokens=limit, batch_size=batch, torch_version=str(torch.__version__),
                device=torch.cuda.get_device_name() if device == 'cuda' else device)
    print(meta, flush=True)
    with (OUT / 'full.partial.jsonl').open('w', encoding='utf8') as out:
        for offset in range(0, len(ids), batch):
            indices = order[offset:offset+batch]
            source = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(ids[i]) for i in indices], batch_first=True,
                padding_value=tok.pad_id).to(device)
            pad = source.eq(tok.pad_id)
            mem = model.transformer.encoder(model.add_positions(source, model.src_emb, model.src_pos),
                                            src_key_padding_mask=pad)
            generated = torch.full((len(indices), limit+1), tok.bos_id, device=device)
            live = torch.arange(len(indices), device=device)
            finished = torch.zeros(len(indices), dtype=torch.bool, device=device)
            for step in range(1, limit+1):
                target = generated[live, :step]
                state = model.transformer.decoder(
                    model.add_positions(target, model.tgt_emb, model.tgt_pos),
                    mem, tgt_mask=mask[:step, :step], memory_key_padding_mask=pad)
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
                    seq = seq[:seq.index(tok.eos_id)+1]
                ref = [x for x in rows['labels'][i] if x != -100]
                record = dict(index=i, english=tok.decode(ids[i]), reference=tok.decode(ref),
                              prediction=tok.decode(seq), ended_with_eos=ended)
                print(json.dumps(record, ensure_ascii=False), file=out)
            out.flush()
            if offset % (batch*5) == 0 or offset+batch >= len(ids):
                print(offset+len(indices), round(time.monotonic()-start, 1), flush=True)
    records = sorted(map(json.loads, (OUT/'full.partial.jsonl').read_text(encoding='utf8').split('\n')[:-1]),
                     key=lambda r:r['index'])
    assert [r['index'] for r in records] == list(range(len(ids)))
    meta.update(samples=len(records), length_limit_count=sum(not r['ended_with_eos'] for r in records),
                elapsed_seconds=time.monotonic()-start, predictions=records)
    (OUT/'test_full.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf8')
    (OUT/'full.partial.jsonl').unlink()


if __name__ == '__main__':
    main()
