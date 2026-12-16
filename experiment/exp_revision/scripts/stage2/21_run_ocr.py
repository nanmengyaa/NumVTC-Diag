"""Run the fixed stage 2 OCR conditions using the original model input APIs."""
import argparse
from contextlib import contextmanager, redirect_stdout
import errno
import fcntl
import importlib.metadata
import io
import json
import math
import os
import time

from stage2_common import DS, DS2, QWEN, OUT, SEED, jsonl, lines, prereg, read, sha, training, write
from gpu_guard import require_free

DS_PROMPT = '<image>\nFree OCR.'
DS_ANTIGUESS = DS_PROMPT + ' Transcribe all numbers verbatim without guessing from context.'
Q_PROMPT = 'Transcribe all text in this image exactly. Output only the text.'
Q_ANTIGUESS = 'Transcribe all text and exact numbers verbatim. Do not infer or guess numbers from context. Output only the text.'
DISK_FULL = 76
MODES = {'Tiny': (512, 64, 73), 'Small': (640, 100, 111), 'Base': (1024, 256, 273),
         'D768': (768, None, 145), 'Q576': (672, 576, 576), 'Q1024': (896, 1024, 1024)}
STUDIES = {
    'permuted_ds': ('deepseek', 'training', ('Small', 'Base'), False, 1.0),
    'permuted_qwen': ('qwen', 'training', ('Q1024',), False, 1.0),
    'downsampled': ('deepseek', 'downsampled', ('Base',), False, 1.0),
    'causal_ds': ('deepseek', 'causal', ('Tiny', 'Small', 'Base'), False, 1.0),
    'causal_qwen': ('qwen', 'causal', ('Q576',), False, 1.0),
    'half': ('deepseek2', 'half', ('D768',), False, 1.0),
    'penalty': ('deepseek2', 'training', ('D768',), False, 1.05),
    'scan': ('deepseek', 'scan', ('Tiny', 'Small', 'Base'), False, 1.0),
    'prompt_ds_default': ('deepseek', 'prompt', ('Tiny',), False, 1.0),
    'prompt_ds_anti': ('deepseek', 'prompt', ('Tiny',), True, 1.0),
    'prompt_qwen_default': ('qwen', 'prompt', ('Q576',), False, 1.0),
    'prompt_qwen_anti': ('qwen', 'prompt', ('Q576',), True, 1.0),
}


def pages_for(dataset):
    return training() if dataset == 'training' else list(jsonl(OUT/f'{dataset}_pages.jsonl'))


@contextmanager
def patch_generate(model, callback):
    saved = model.generate
    model.generate = callback
    try:
        yield
    finally:
        model.generate = saved


def decode(tokenizer, ids, deepseek):
    text = tokenizer.decode(ids, skip_special_tokens=not deepseek, clean_up_tokenization_spaces=False)
    if deepseek:
        stop = tokenizer.decode([tokenizer.eos_token_id], skip_special_tokens=False)
        if text.endswith(stop):
            text = text[:-len(stop)]
    return text


class Runner:
    def __init__(self, model):
        import torch
        from transformers import AutoModel, AutoProcessor, AutoTokenizer
        self.torch, self.name = torch, model
        torch.set_num_threads(4)
        torch.manual_seed(SEED)
        if model == 'qwen':
            from transformers import Qwen2_5_VLForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(QWEN, local_files_only=True)
            self.tokenizer = self.processor.tokenizer
            self.tokenizer.padding_side = 'left'
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                QWEN, local_files_only=True, torch_dtype=torch.bfloat16,
                attn_implementation='eager', device_map={'': 0}).eval()
        else:
            path = DS if model == 'deepseek' else DS2
            self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
            self.model = AutoModel.from_pretrained(path, trust_remote_code=True, use_safetensors=True,
                local_files_only=True, torch_dtype=torch.bfloat16, _attn_implementation='eager').eval().cuda()
        self.generate = self.model.generate

    def infer_options(self, mode, anti):
        size, _, _ = MODES[mode]
        return dict(prompt=DS_ANTIGUESS if anti else DS_PROMPT,
                    output_path=str(OUT/'infer_scratch'/self.name),
                    base_size=size, image_size=size, crop_mode=False, save_results=False, eval_mode=True)

    def _ds(self, pages, mode, anti, kwargs, official, replay):
        torch = self.torch
        options = self.infer_options(mode, anti)
        if official:
            assert len(pages) == 1
            captured = []
            def capture(ids, **inputs):
                inputs.update(kwargs)
                inputs.pop('temperature', None)
                result = self.generate(ids, **inputs)
                captured.append((result, ids.shape[1], [int(inputs['images_seq_mask'].sum())]))
                return result.sequences

            with patch_generate(self.model, capture):
                text = self.model.infer(self.tokenizer, image_file=pages[0]['image'], **options)
            result, size, counts = captured[0]
            return result, size, counts, [text]

        prepared = []
        def collect(ids, **inputs):
            prepared.append((ids, inputs))
            return ids

        with patch_generate(self.model, collect):
            for page in pages:
                self.model.infer(self.tokenizer, image_file=page['image'], **options)
        size = prepared[0][0].shape[1]
        assert all(ids.shape[1] == size for ids, _ in prepared)
        batch = torch.cat([ids for ids, _ in prepared])
        inputs = dict(prepared[0][1], **kwargs)
        inputs.pop('temperature', None)
        inputs.update(
            images=[image for _, k in prepared for image in k['images']],
            images_seq_mask=torch.cat([k['images_seq_mask'] for _, k in prepared]),
            images_spatial_crop=torch.cat([k['images_spatial_crop'] for _, k in prepared]),
        )
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = self.generate(batch, **inputs)
        official_texts = None
        if replay:
            official_texts = []
            for i, page in enumerate(pages):
                # Feed the exact batch sequence to the model's own postprocessing.
                sequence = result.sequences[i:i+1]
                eos = (sequence[0, size:] == self.tokenizer.eos_token_id).nonzero()
                if eos.numel():
                    sequence = sequence[:, :size + int(eos[0, 0]) + 1]
                def serve(*_args, **_inputs):
                    return sequence
                with patch_generate(self.model, serve):
                    official_texts.append(self.model.infer(self.tokenizer, image_file=page['image'], **options))
        return result, size, inputs['images_seq_mask'].sum(1).tolist(), official_texts

    def _qwen(self, pages, mode, anti, kwargs):
        from PIL import Image
        _, budget, _ = MODES[mode]
        message = [dict(role='user', content=[dict(type='image'), dict(type='text',
                   text=Q_ANTIGUESS if anti else Q_PROMPT)])]
        prompt = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        images = []
        for page in pages:
            with Image.open(page['image']) as image:
                images.append(image.convert('RGB'))
        inputs = self.processor(text=[prompt]*len(pages), images=images, padding=True,
                                min_pixels=budget*28*28, max_pixels=budget*28*28, return_tensors='pt').to(self.model.device)
        size = inputs['input_ids'].shape[1]
        result = self.generate(**inputs, **kwargs)
        official = self.processor.batch_decode(result.sequences[:, size:], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
        return result, size, (inputs['image_grid_thw'].prod(dim=1)//4).tolist(), official

    def token_scores(self, ids, scores, i, text):
        torch = self.torch
        records = []
        previous = ''
        for start in range(0, len(ids), 64):
            end = min(len(ids), start+64)
            lp = torch.stack([score[i] for score in scores[start:end]]).float().log_softmax(-1)
            best, indices = lp.topk(5, dim=1)
            wanted = torch.tensor(ids[start:end], device=lp.device)
            assert torch.equal(lp.argmax(1), wanted)
            logp = lp.gather(1, wanted[:, None]).squeeze(1).tolist()
            top_ids, top_p = indices.tolist(), best.exp().tolist()
            for j, value in enumerate(logp, start):
                current = decode(self.tokenizer, ids[:j+1], self.name != 'qwen')
                offset = len(previous)
                if not current.startswith(previous):
                    offset = 0
                    while offset < min(len(previous), len(current)) and previous[offset] == current[offset]:
                        offset += 1
                records.append(dict(id=ids[j], probability=math.exp(value), log_probability=value,
                                    top5_ids=top_ids[j-start], top5_probabilities=top_p[j-start],
                                    char_span=[offset, len(current)]))
                previous = current
        assert previous == text
        return records

    def run(self, pages, mode, anti, penalty, official=False, replay=False):
        start = time.monotonic()
        kwargs = dict(do_sample=False, num_beams=1, max_new_tokens=2048, output_scores=True,
                      return_dict_in_generate=True, no_repeat_ngram_size=0, repetition_penalty=penalty)
        # Official DeepSeek preprocessing prints diagnostics for every image.
        with self.torch.inference_mode(), redirect_stdout(io.StringIO()):
            if self.name == 'qwen':
                result, prompt_size, counts, official_texts = self._qwen(pages, mode, anti, kwargs)
            else:
                result, prompt_size, counts, official_texts = self._ds(pages, mode, anti, kwargs, official, replay)
            assert counts == [MODES[mode][2]] * len(pages), counts
            stop = self.model.generation_config.eos_token_id if self.name == 'qwen' else self.tokenizer.eos_token_id
            stop_ids = set(stop if isinstance(stop, list) else [stop])
            records = []
            for i, page in enumerate(pages):
                ids = result.sequences[i, prompt_size:].tolist()
                eos = next((j for j, token in enumerate(ids) if token in stop_ids), None)
                if eos is not None:
                    ids = ids[:eos+1]
                text = decode(self.tokenizer, ids, self.name != 'qwen')
                tokens = self.token_scores(ids, result.scores, i, text)
                if official_texts is not None:
                    assert (text == official_texts[i] if self.name == 'qwen'
                            else text.strip() == official_texts[i].strip()), page['id']
                ngrams = [tuple(ids[j:j+31]) for j in range(len(ids)-30)]
                repeat = len(ngrams) != len(set(ngrams))
                with open(page['truth'], encoding='utf-8') as stream:
                    truth_tokens = len(self.tokenizer.encode(stream.read(), add_special_tokens=False))
                overlong = len(ids) > 2*truth_tokens
                prompt_kind = 'anti' if anti else 'free'
                records.append(dict(key=f'{self.name}:{mode}:{prompt_kind}:{page["id"]}',
                    model=self.name, mode=mode, prompt_kind=prompt_kind, page_id=page['id'],
                    kind=page['kind'], index=page['index'], text=text, tokens=tokens,
                    official_text=official_texts[i] if official_texts else None,
                    token_text_exact=True, visual_tokens_including_separators=counts[i],
                    nominal_budget=MODES[mode][1], new_tokens=len(ids), truth_tokens=truth_tokens,
                    repeat_31gram=repeat, length_over2x=overlong, runaway=repeat or overlong,
                    truncated=len(ids)==2048 and ids[-1] not in stop_ids,
                    repetition_penalty=penalty, batch_size=len(pages),
                    gpu=os.environ['CUDA_VISIBLE_DEVICES']))
        elapsed = time.monotonic()-start
        for record in records:
            record.update(seconds=elapsed/len(pages), batch_seconds=elapsed)
        return records


def assert_saved(row, mode):
    assert row['token_text_exact'] and row['visual_tokens_including_separators'] == MODES[mode][2]
    assert row['new_tokens'] == len(row['tokens'])
    for t in row['tokens']:
        assert 0 <= t['probability'] <= 1 and math.isfinite(t['log_probability'])
        assert len(t['top5_ids']) == len(t['top5_probabilities']) == 5
        assert 0 <= t['char_span'][0] <= t['char_span'][1]


def recover_tail(path):
    """Preserve an interrupted append before resuming at the last complete line."""
    with path.open('rb+') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return
            if not line.endswith(b'\n'):
                interrupted = path.with_name(f'{path.stem}_partial_{time.time_ns()}.json-fragment')
                interrupted.write_bytes(line)
                stream.seek(start)
                stream.truncate()
                print('Preserved interrupted record', interrupted, flush=True)
                return


def run_study(engine, study, batch, gpu, protocol):
    model, dataset, modes, anti, penalty = STUDIES[study]
    assert model == engine.name
    if dataset == 'causal':
        assert read(OUT/'manipulation.json')['prereg_sha256'] == protocol
    pages = pages_for(dataset)
    raw = OUT/'raw'/study
    raw.mkdir(exist_ok=True, parents=True)
    with (raw/'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for mode in modes:
            path = raw/(mode+'.jsonl')
            smoke_path = raw/(mode+'_smoke.jsonl')
            receipt_path = raw/(mode+'_preflight.json')
            batch_smoke = raw/(mode+'_batch_smoke.jsonl')
            if path.exists() and not receipt_path.exists():
                raise ValueError(f'Full outputs exist without a preflight receipt for {study} {mode}')
            if receipt_path.exists():
                receipt = read(receipt_path)
                assert receipt['prereg_sha256'] == protocol and receipt['gpu_uuid'] == gpu['uuid']
                assert receipt['batch'] == batch and receipt['smoke_sha256'] == sha(smoke_path)
                assert receipt['batch_smoke_sha256'] == sha(batch_smoke)
            else:
                chosen = [pages[i] for i in (0, 1, 2, 3, 4)]
                records = []
                for page in chosen:
                    records.extend(engine.run([page], mode, anti, penalty, official=True))
                lines(smoke_path.relative_to(OUT), records)
                checked = list(jsonl(smoke_path))
                assert len(checked) == 5
                for row in checked:
                    assert_saved(row, mode)
                    assert row['official_text'] is not None
                batch_records = []
                for start in range(0, 5, batch):
                    batch_records.extend(engine.run(pages[start:start+batch], mode, anti, penalty, replay=True))
                batch_records = batch_records[:5]
                lines(batch_smoke.relative_to(OUT), batch_records)
                batch_records = list(jsonl(batch_smoke))
                assert [r['page_id'] for r in batch_records] == [p['id'] for p in chosen]
                for row in batch_records:
                    assert_saved(row, mode)
                    assert row['official_text'] is not None
                ids = {r['page_id']: [t['id'] for t in r['tokens']] for r in checked}
                batch_matches = [r['page_id'] for r in batch_records if [t['id'] for t in r['tokens']] == ids[r['page_id']]]
                write(receipt_path.relative_to(OUT), dict(study=study, mode=mode, batch=batch,
                    official_pages=[r['page_id'] for r in checked], probability_disk_check=True,
                    batch_smoke_pages=len(batch_records), exact_serial_vs_batch=batch_matches,
                    smoke_sha256=sha(smoke_path), batch_smoke_sha256=sha(batch_smoke),
                    gpu_uuid=gpu['uuid'], prereg_sha256=protocol))
                print('Five-page preflight PASS', study, mode, 'serial/batch exact',
                      len(batch_matches), '/', len(batch_records), flush=True)
            done = {}
            if path.exists():
                recover_tail(path)
                for row in jsonl(path):
                    assert_saved(row, mode)
                    assert row['page_id'] not in done
                    done[row['page_id']] = row['key']
            assert set(done) <= {p['id'] for p in pages}
            with path.open('a', encoding='utf-8', buffering=1) as stream:
                for start in range(0, len(pages), batch):
                    selected = pages[start:start+batch]
                    if all(p['id'] in done for p in selected):
                        continue
                    records = engine.run(selected, mode, anti, penalty)
                    payload = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n'
                                      for r in records if r['page_id'] not in done)
                    stream.write(payload)
                    stream.flush()
                    if (start//batch) % 10 == 0 or start+batch >= len(pages):
                        print(study, mode, min(start+batch, len(pages)), '/', len(pages),
                              'batch_seconds', round(records[0]['batch_seconds'], 2), flush=True)
            assert {r['page_id'] for r in jsonl(path)} == {p['id'] for p in pages}
            write((raw/(mode+'_done.json')).relative_to(OUT),
                  dict(pages=len(pages), sha256=sha(path), gpu_uuid=gpu['uuid']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('studies', choices=STUDIES, nargs='+')
    parser.add_argument('--batch', type=int, default=4, choices=range(1, 6))
    args = parser.parse_args()
    names = {STUDIES[s][0] for s in args.studies}
    assert len(names) == 1
    protocol = prereg()
    assert (OUT/'frozen_inputs.json').is_file()
    gpu = require_free(args.studies[0])
    model = names.pop()
    runner = Runner(model)
    write(f'gpu/{args.studies[0]}_environment.json',
          dict(model=model, gpu=gpu, python=os.sys.version, executable=os.sys.executable,
               weight_path=str({'deepseek': DS, 'deepseek2': DS2, 'qwen': QWEN}[model].resolve()),
               packages={p: importlib.metadata.version(p) for p in
                         ['torch', 'torchvision', 'transformers', 'tokenizers', 'Pillow']}))
    for study in args.studies:
        run_study(runner, study, args.batch, gpu, protocol)


if __name__ == '__main__':
    try:
        main()
    except OSError as error:
        if error.errno != errno.ENOSPC:
            raise
        raise SystemExit(DISK_FULL) from error
