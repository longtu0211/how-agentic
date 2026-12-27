# 【读】文件地图（3-3 experiment.py）：KV 复用实验 —— 同一前缀，全量重算 vs 复用 DynamicCache：输出 logits 是否在容差内一致、耗时/缓存占用如何
# 【读】固定环境：CPU + float32 + eager attention + 确定性算法（configure() 强制校验）
# 【读】run() 主线：加载模型 → 构造固定 token 序列 → 预热 → 对每个 case/重复/位置 对比 full 与 cached 两条路径 → 保存 logits.npz → 审计 → 渲染
# 【读】关键：cached 路径只在第 0 步喂整段（建立 cache），之后每步只喂 1 个新 token 并带着 cache 前向
"""Compare full-prefix recomputation and DynamicCache on a prescribed token path."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# 【Py】os.environ[...]：进程级环境变量（≈ Java System.setProperty）；强制离线、只允许 torch 后端
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'
import numpy as np
import psutil
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama import modeling_llama
from transformers import cache_utils
from assets import ROOT, folder, profile, read, save, sha, validate


# 【读】sources：把参与实验的所有源码/配置/库文件的 sha256 记进 manifest，保证结果可追溯、可审计
def sources(model_name):
    names = ['experiment.py', 'verify_run.py', 'assets.py', 'models.json', 'protocol.json', 'cases.json']
    result = {name: sha(ROOT/name) for name in names}
    result['asset_manifest.json'] = sha(folder(model_name)/'asset_manifest.json')
    result['modeling_llama.py'] = sha(modeling_llama.__file__)
    result['cache_utils.py'] = sha(cache_utils.__file__)
    return result


# 【读】configure：只支持 CPU/float32/eager 这一种受控后端；设置线程数、随机种子、确定性算法
def configure(protocol):
    if (protocol['device'], protocol['dtype'], protocol['attention_implementation']) != ('cpu', 'float32', 'eager'):
        raise ValueError('This verified adapter supports CPU float32 eager; use a separate protocol for other backends')
    torch.set_num_threads(protocol['intraop_threads'])
    torch.set_num_interop_threads(protocol['interop_threads'])
    torch.manual_seed(protocol['seed'])
    torch.use_deterministic_algorithms(True)


# 【读】load_model：先校验资产再加载；只接受 llama 系模型（缓存布局适配的是 transformers 的 Llama 实现）
def load_model(model_name):
    validate(model_name)
    path = folder(model_name)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                              use_safetensors=True, dtype=torch.float32, attn_implementation='eager')
    if model.config.model_type != 'llama':
        raise ValueError('This adapter has been implemented for the Llama-family cache layout only')
    # 【读】eval() 切推理模式 + requires_grad_(False) 关闭梯度：只为测量，不训练
    model.eval().requires_grad_(False)
    return model, tokenizer


# 【读】token_path：构造固定 token 序列 —— 编码 case 文本，重复拼到够长，截取 prefix_tokens + continuation_steps 个
def token_path(case, tokenizer, steps):
    body = tokenizer.encode(case['text'], add_special_tokens=False)
    if not body: raise ValueError('Empty tokenized input')
    # 【读】若词表有 BOS 则加在最前（verify_run.py 会按同样规则重算）
    start = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    needed = case['prefix_tokens'] + steps
    ids = (start + body * (needed // len(body) + 2))[:needed]
    return ids


# 【读】数值对比：按容差 atol + rtol*|a| 判断 allclose；另给最大绝对误差、RMSE、违例数、top1 是否一致
def compare(full, cached, protocol):
    a, b = full.astype(np.float64), cached.astype(np.float64)
    difference = np.abs(a-b)
    bound = protocol['atol'] + protocol['rtol']*np.abs(a)
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    return {'allclose': finite and bool((difference <= bound).all()), 'finite': finite,
            'max_absolute_error': float(difference.max()), 'root_mean_square_error': float(np.sqrt(((a-b)**2).mean())),
            'max_tolerance_ratio': float((difference/bound).max()), 'violations': int((difference > bound).sum()),
            'full_top1': int(a.argmax()), 'cached_top1': int(b.argmax()), 'top1_equal': bool(a.argmax() == b.argmax())}


# 【读】cache_snapshot：记录每层 K/V 的形状/元素数/字节数，以及对“初始前缀部分”的 K/V 算 sha256 摘要
def cache_snapshot(cache, initial_length):
    layers, digest, seen_storage = [], hashlib.sha256(), {}
    logical_bytes = 0
    for index, layer in enumerate(cache.layers):
        entry = {'layer': index}
        for kind, tensor in [('key', layer.keys), ('value', layer.values)]:
            size = tensor.numel()*tensor.element_size()
            logical_bytes += size
            # 【Py】tensor.untyped_storage() / data_ptr()：看张量底层内存存储；不同层可能共享同一存储，所以要按地址去重统计
            storage = tensor.untyped_storage()
            seen_storage[storage.data_ptr()] = storage.nbytes()
            digest.update(tensor[:, :, :initial_length, :].contiguous().numpy().tobytes())
            entry[kind] = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'elements': tensor.numel(), 'logical_bytes': size}
        layers.append(entry)
    return {'sequence_length': int(cache.get_seq_length()), 'layers': layers, 'logical_bytes': logical_bytes,
            'unique_storage_bytes': sum(seen_storage.values()), 'initial_prefix_sha256': digest.hexdigest()}


# 【读】统一前向函数：full 路径不传 cache；cached 路径传 past_key_values=cache
def forward(model, ids, total_length, cache, cached):
    # 【读】关键参数：position_ids / cache_position 指定 token 在序列中的位置；use_cache 控制是否读写缓存；logits_to_keep=1 只留最后一个位置的输出
    positions = torch.arange(total_length-len(ids), total_length, dtype=torch.long)
    kwargs = {'input_ids': torch.tensor([ids], dtype=torch.long),
              'attention_mask': torch.ones((1, total_length), dtype=torch.long),
              'position_ids': positions.unsqueeze(0), 'cache_position': positions,
              'use_cache': cached, 'logits_to_keep': 1, 'return_dict': True}
    # 【读】只有 cached 路径传 past_key_values；full 路径每次从零重算全部前缀
    if cached: kwargs['past_key_values'] = cache
    start = time.perf_counter()
    output = model(**kwargs)
    elapsed = time.perf_counter()-start
    # 【读】logits 转成 numpy（脱离计算图）并 copy；断言 full 路径不返回缓存
    logits = output.logits[0, -1].detach().numpy().copy()
    if not cached and output.past_key_values is not None: raise AssertionError('Reference unexpectedly returned a cache')
    return logits, elapsed


# 【读】run：实验主流程
def run(args):
    protocol = read(ROOT/'protocol.json')
    fingerprints = sources(args.model)
    # 【读】test split 必须传 --freeze 且源码指纹与冻结记录一致，防止“看了测试结果再改代码”
    if args.split == 'test' and (not args.freeze or read(args.freeze)['files'] != fingerprints):
        raise ValueError('Test requires a matching frozen protocol')
    configure(protocol)
    model, tokenizer = load_model(args.model)
    cases = read(ROOT/'cases.json')[args.split]
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out = ROOT/'runs'/run_id; out.mkdir(parents=True)
    for name in fingerprints:
        path = folder(args.model)/name if name == 'asset_manifest.json' else Path(modeling_llama.__file__) if name == 'modeling_llama.py' else Path(cache_utils.__file__) if name == 'cache_utils.py' else ROOT/name
        dest = out/'sources'/name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path,dest)
    for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']:
        shutil.copyfile(folder(args.model)/name, out/'sources'/name)
    if args.freeze: shutil.copyfile(args.freeze, out/'freeze.json')
    manifest = {'run_id': run_id, 'created_at': datetime.now(timezone.utc).isoformat(), 'model_profile': args.model,
                'model': profile(args.model), 'split': args.split, 'sources': fingerprints, 'status': 'running',
                'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'processor': platform.processor(),
                                'packages': {name: importlib.metadata.version(name) for name in ['torch','transformers','numpy','tokenizers','safetensors','psutil']},
                                'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(), 'device': 'cpu', 'dtype': 'torch.float32',
                                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()},
                'model_config': model.config.to_dict(), 'model_training': model.training,
                'actual_attention_implementation': model.config._attn_implementation,
                'actual_parameter_dtypes': sorted({str(p.dtype) for p in model.parameters()}),
                'actual_parameter_devices': sorted({str(p.device) for p in model.parameters()}),
                'tokenizer_bos_token_id': tokenizer.bos_token_id,
                'parameter_logical_bytes': sum(p.numel()*p.element_size() for p in model.parameters()),
                'scope': 'One pinned pretrained model; prescribed token path; local compute consistency, not model quality or production latency'}
    save(out/'manifest.json', manifest)
    paths = {case['id']: token_path(case, tokenizer, protocol['continuation_steps']) for case in cases}
    save(out/'inputs.json', {case['id']: {'token_ids': paths[case['id']], 'decoded': tokenizer.decode(paths[case['id']]), 'prefix_tokens': case['prefix_tokens']} for case in cases})
    arrays, rows, process = {}, [], psutil.Process()
    try:
        # 【Py】with torch.inference_mode(): 关闭 autograd 的推理上下文（≈ Java try-with-resources 包一段无副作用计算，退出即恢复）
        with torch.inference_mode():
            warm_ids = next(iter(paths.values()))[:8]
            # 【读】预热 2 轮（不计入结果）：避免首次运行的懒初始化影响计时
            for _ in range(2):
                forward(model, warm_ids, len(warm_ids), None, False)
                warm_cache = DynamicCache(config=model.config)
                forward(model, warm_ids, len(warm_ids), warm_cache, True)
                forward(model, [warm_ids[-1]], len(warm_ids)+1, warm_cache, True)
                del warm_cache
            # 【读】三层循环：case → 重复次数 → 位置 step（step=0 是预填充，之后是逐步续算）
            for case_index, case in enumerate(cases):
                ids = paths[case['id']]; initial = case['prefix_tokens']
                for repeat in range(protocol['repeats'][args.split]):
                    gc.collect()
                    cache = DynamicCache(config=model.config)
                    initial_digest = None
                    for step in range(protocol['continuation_steps']+1):
                        n = initial + step
                        # 【读】交替顺序：full/cached 谁先谁后按奇偶翻转，抵消执行顺序带来的计时偏差
                        order = ['full','cached'] if (case_index+repeat+step)%2 == 0 else ['cached','full']
                        outputs, times, rss = {}, {}, {}
                        for method in order:
                            # 【读】full 路径每步重喂 ids[:n]；cached 路径第 0 步喂整段，之后只喂 1 个新 token（ids[n-1]）
                            feed = ids[:n] if method == 'full' or step == 0 else [ids[n-1]]
                            outputs[method], times[method] = forward(model, feed, n, cache, method == 'cached')
                            rss[method] = process.memory_info().rss
                        # 【读】每步记录：两条路径实际输入、耗时、内存、缓存快照、历史前缀是否保持不变、数值对比结果
                        snapshot = cache_snapshot(cache, initial)
                        if initial_digest is None: initial_digest = snapshot['initial_prefix_sha256']
                        key = f"{case['id']}_r{repeat+1}_s{step}"
                        for method in ['full','cached']: arrays[key+'_'+method] = outputs[method]
                        # 【读】每行测量完整保存后可重放：输入 ids、位置、耗时、缓存形状、比对指标
                        row = {'key': key, 'case_id': case['id'], 'repeat': repeat+1, 'step': step, 'stage': 'prefill' if step == 0 else 'continuation',
                               'order': order, 'processed_tokens': n, 'prediction_position_zero_based': n,
                               'full_input_ids': ids[:n], 'cached_input_ids': ids[:n] if step == 0 else [ids[n-1]],
                               'attention_mask_length': n, 'cached_positions': list(range(n)) if step == 0 else [n-1],
                               'next_prescribed_token': ids[n] if n < len(ids) else None, 'seconds': times, 'rss_after_forward_bytes': rss,
                               'cache': snapshot, 'historical_prefix_preserved': snapshot['initial_prefix_sha256'] == initial_digest,
                               **compare(outputs['full'],outputs['cached'],protocol)}
                        rows.append(row)
                    del cache
                    print(f"{case['id']} repeat={repeat+1}: {sum(r['allclose'] for r in rows if r['case_id']==case['id'] and r['repeat']==repeat+1)}/{protocol['continuation_steps']+1} positions within tolerance",flush=True)
        # 【读】logits 全部存进压缩 npz；measurements.json 存每行证据；manifest 记录产物 sha256 后调 verify_run 审计
        np.savez_compressed(out/'logits.npz', **arrays)
        save(out/'measurements.json', rows)
        manifest.update(status='complete', completed_at=datetime.now(timezone.utc).isoformat(),
                        artifacts={name: sha(out/name) for name in ['inputs.json','measurements.json','logits.npz']})
        save(out/'manifest.json',manifest)
        # 【读】离线审计：verify_run.verify(out) 复算全部产物与断言
        from verify_run import verify
        verify(out)
    except Exception as exc:
        manifest.update(status='failed',error_type=type(exc).__name__)
        save(out/'manifest.json',manifest)
        raise
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from result_view import render
    render(out)
    print('RUN='+str(out),flush=True)


# 【读】CLI：freeze（记录当前源码指纹，供 test 用）/ run（--model / --split / 可选 --freeze）
def main():
    parser=argparse.ArgumentParser(__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    freeze=sub.add_parser('freeze');freeze.add_argument('--model',required=True);freeze.add_argument('--output',type=Path,required=True)
    execute=sub.add_parser('run');execute.add_argument('--model',required=True);execute.add_argument('--split',choices=['development','test'],required=True);execute.add_argument('--freeze',type=Path)
    args=parser.parse_args()
    # 【读】freeze：把当前源码 + 配置指纹写到指定 json，之后 test 必须与之匹配才算合法
    if args.command=='freeze':
        validate(args.model)
        save(args.output,{'frozen_at':datetime.now(timezone.utc).isoformat(),'files':sources(args.model),'model_profile':args.model})
    else: run(args)


if __name__=='__main__': main()
