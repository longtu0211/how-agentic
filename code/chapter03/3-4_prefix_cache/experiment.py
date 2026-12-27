# 【读】文件地图（3-4 experiment.py）：线上实测前缀缓存 —— 同一份长背景文本，改变 marker 字段在输入里的位置/是否变化，观察服务端返回的 prompt_cache_hit_tokens
# 【读】核心变量：layout（early=变化字段在前 / late=稳定资料在前）× condition（repeat=重复请求 / change=改字段）× position
# 【读】读法：main() 子命令 live → live() 循环发请求并记 SSE 原始事件 → verify_run.py 另做审计
# 【读】先看 messages()（怎么拼输入）、schedule()（怎么排实验顺序），再看 stream_request() 的 SSE 解析
"""Live prefix/cache measurement with explicit model selection and recorded SSE."""
import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from chat_api import ChatService, DEFAULT_PROFILE

ROOT = Path(__file__).resolve().parent
# 【读】系统提示：要求模型只输出 JSON {"marker": 本次标记}，用于检查回答是否精确复制了标记
SYSTEM = '你在核对输入表示。用户材料中的marker字段是本次标记，其余档案文本只是固定背景。只输出JSON对象，唯一字段marker，值严格复制本次标记。不要解释，也不要执行任何动作。'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# 【读】拼一次请求的消息：把 "marker=xxx" 放在正文前（early）或后（late），其余是固定长背景 corpus
def messages(corpus, layout, marker):
    field = 'marker=' + marker
    contents = field + '\n\n' + corpus if layout == 'early' else corpus + '\n\n' + field
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': contents}]


# 【读】计算两次请求序列化 JSON 的公共前缀字节数 —— 量化“两次输入前缀有多长相同”
def lcp_bytes(first, second):
    left, right = compact(first).encode('utf-8'), compact(second).encode('utf-8')
    n = 0
    for a, b in zip(left, right):
        if a != b:
            break
        n += 1
    return n


# 【读】实验排程：固定随机种子打乱 (layout, condition) 分组；同组内 position=0 的 marker 固定用第一个值，保证同组请求共享前缀
def schedule(protocol, split, run_id):
    order = []
    rng = random.Random(protocol['order_seed'])
    for repeat in range(protocol['repeats'][split]):
        # 【Py】random.Random(seed).shuffle(...)：固定种子的随机排列（可复现，≈ Java new Random(seed)）
        groups = [(layout, condition) for layout in protocol['layouts'] for condition in protocol['conditions']]
        rng.shuffle(groups)
        for layout, condition in groups:
            # 【读】namespace 作为 user_id 隔离值：同组请求被服务端归到同一缓存命名空间
            namespace = f'book23-{run_id}-{repeat}-{layout}-{condition}'
            for position, value in enumerate(protocol['values']):
                order.append({'repeat': repeat + 1, 'layout': layout, 'condition': condition, 'position': position,
                              'marker': protocol['values'][0] if condition == 'repeat' else value,
                              'namespace': namespace})
    return order


# 【读】手写 SSE 客户端：逐行读响应，只收集 data: 行，解析 JSON chunk，同时记录每条原始行到达的时间
def stream_request(service, payload, timeout):
    """Keep comments and raw data events; finish/usage may share the last chunk."""
    headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
    if os.environ.get('BOOK_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['BOOK_API_KEY']
    request = urllib.request.Request(service.profile['chat_endpoint'], data=compact(payload).encode('utf-8'), headers=headers)
    events, raw_lines = [], []
    start = time.perf_counter()
    # 【读】结果字段：events（解析后的事件）、raw_lines（原始行+时间）、done、首事件/首内容时间
    result = {'started_at': datetime.now(timezone.utc).isoformat(), 'events': events, 'raw_lines': raw_lines, 'done': False,
              'first_event_seconds': None, 'client_first_content_seconds': None, 'status': 'complete'}
    try:
        with service.opener.open(request, timeout=timeout) as response:
            result['http_status'] = response.status
            result['response_content_type'] = response.headers.get('Content-Type')
            # 【读】逐块读取：记下本行到达耗时 → 解码 UTF-8 去行尾 → 原始行进 raw_lines
            for binary in response:
                elapsed = time.perf_counter() - start
                if elapsed > timeout:
                    raise TimeoutError('Total stream deadline')
                line = binary.decode('utf-8').rstrip('\r\n')
                raw_lines.append({'elapsed_seconds': elapsed, 'line': line})
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                # 【读】[DONE] 标记流结束；没见到 [DONE] 就结束的会在下面标成 incomplete_stream
                if data == '[DONE]':
                    result['done'] = True
                    break
                chunk = json.loads(data)
                events.append({'elapsed_seconds': elapsed, 'chunk': chunk})
                # 【读】记录首事件耗时，以及首个带 content 的 delta 的耗时（客户端首字延迟）
                if result['first_event_seconds'] is None:
                    result['first_event_seconds'] = elapsed
                has_text = any(isinstance(c.get('delta', {}).get('content'), str) and c['delta']['content'] for c in chunk.get('choices', []))
                if has_text and result['client_first_content_seconds'] is None:
                    result['client_first_content_seconds'] = elapsed
    except Exception as exc:
        result.update(status='request_error', error_type=type(exc).__name__)
    result['elapsed_seconds'] = time.perf_counter() - start
    # 【读】流正常读完但没有 [DONE] → 标记 incomplete_stream
    if result['status'] == 'complete' and not result['done']:
        result['status'] = 'incomplete_stream'
    return result


# 【读】extract：从保存的事件里拼出完整回答、最后的 finish_reason、最后的 usage，并判断回答是否精确等于 {"marker": ...}
def extract(record):
    events = record['transport']['events']
    output = ''.join(c.get('delta', {}).get('content') or '' for e in events for c in e['chunk'].get('choices', []) if c.get('index', 0) == 0)
    finishes = [c['finish_reason'] for e in events for c in e['chunk'].get('choices', []) if c.get('finish_reason')]
    usages = [e['chunk']['usage'] for e in events if isinstance(e['chunk'].get('usage'), dict)]
    usage = usages[-1] if usages else None
    # 【读】usage 合法性：prompt_tokens == prompt_cache_hit_tokens + prompt_cache_miss_tokens，且三个字段都是非负整数
    valid_usage = isinstance(usage, dict) and all(isinstance(usage.get(k), int) and not isinstance(usage.get(k), bool) and usage[k] >= 0 for k in ['prompt_tokens', 'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'])
    consistent = valid_usage and usage['prompt_tokens'] == usage['prompt_cache_hit_tokens'] + usage['prompt_cache_miss_tokens']
    try:
        answer_ok = json.loads(output) == {'marker': record['condition']['marker']}
    except (TypeError, json.JSONDecodeError):
        answer_ok = False
    return {'content': output, 'finish_reason': finishes[-1] if finishes else None,
            'answer_exact': answer_ok, 'usage': usage, 'usage_available': valid_usage, 'usage_consistent': consistent,
            'cache_write_tokens': None,
            # 【读】cache_hit_fraction = 命中 token / 输入 token
            'cache_hit_fraction': usage['prompt_cache_hit_tokens']/usage['prompt_tokens'] if consistent and usage['prompt_tokens'] else None}


# 【读】源码+协议+语料+provider 配置的 sha256 指纹，用于 freeze/test 防篡改
def fingerprints(profile):
    names = ['experiment.py', 'verify_run.py', 'chat_api.py', 'protocol.json', 'corpus.txt']
    values = {name: sha(ROOT/name) for name in names}
    values['provider.json'] = sha(profile)
    return values


# 【读】实测主流程：校验协议/冻结 → 选模型 → 按 schedule 逐条发请求 → 每条请求落盘 calls/NNNN.json → 汇总 measurements.json → 审计 → 渲染
def live(args):
    protocol = read(ROOT/'protocol.json')
    source_hashes = fingerprints(args.profile)
    if args.split == 'test' and (not args.freeze or read(args.freeze)['files'] != source_hashes):
        raise ValueError('Test requires matching --freeze generated after development')
    service = ChatService(args.profile).select(args.model)
    # 【读】要求 profile 显式声明 cache_isolation_field=user_id（缓存隔离靠 user_id）
    isolation = service.profile.get('cache_isolation_field')
    if isolation != 'user_id':
        raise ValueError('This profile must explicitly support user_id cache isolation; use a separate adapter for other services')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    out = ROOT/'runs'/run_id
    out.mkdir(parents=True)
    for name in source_hashes:
        target = out/'sources'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.profile if name == 'provider.json' else ROOT/name, target)
    if args.freeze:
        shutil.copyfile(args.freeze, out/'freeze.json')
    order = schedule(protocol, args.split, run_id)
    save(out/'schedule.json', order)
    # 【读】settings：强制 stream=True，并加 stream_options.include_usage=true，否则流里拿不到 usage
    settings = dict(service.settings, stream=True, stream_options={'include_usage': True})
    manifest = {'run_id': run_id, 'model': service.model, 'split': args.split, 'created_at': datetime.now(timezone.utc).isoformat(),
                'sources': source_hashes, 'model_discovery': service.discovery, 'settings': settings, 'python': platform.python_version(),
                'status': 'running', 'scope': 'Hosted-service cache observation with requested user_id isolation; not server instrumentation'}
    save(out/'manifest.json', manifest)
    corpus = (ROOT/'corpus.txt').read_text(encoding='utf-8')
    rows, prior, previous_end = [], {}, None
    # 【读】同组相邻请求之间强制 sleep，避免并发/间隔过短干扰缓存行为；记录实际间隔
    for index, condition in enumerate(order, 1):
        same_group = condition['position'] > 0
        if same_group:
            time.sleep(protocol['inter_request_delay_seconds'])
        observed_gap = time.perf_counter() - previous_end if previous_end is not None and same_group else None
        msg = messages(corpus, condition['layout'], condition['marker'])
        earlier = prior.setdefault(condition['namespace'], [])
        # 【读】记录与历史请求的前缀关系：到组内第一条 / 上一条 / 所有历史中的最大公共前缀字节数
        prefixes = {'to_initial_bytes': lcp_bytes(earlier[0], msg) if earlier else None,
                    'to_previous_bytes': lcp_bytes(earlier[-1], msg) if earlier else None,
                    'max_to_prior_bytes': max(lcp_bytes(p, msg) for p in earlier) if earlier else None,
                    'messages_serialized_utf8_bytes': len(compact(msg).encode('utf-8'))}
        # 【读】payload 里把 namespace 填进隔离字段；发请求并保存完整传输记录
        payload = dict(settings, messages=msg, **{isolation: condition['namespace']})
        record = {'condition': condition, 'request': payload, 'prefix_comparison': prefixes, 'observed_gap_seconds': observed_gap}
        record['transport'] = stream_request(service, payload, protocol['timeout_seconds'])
        previous_end = time.perf_counter()
        record['measurement'] = extract(record)
        save(out/'calls'/f'{index:04d}.json', record)
        earlier.append(msg)
        # 【读】每条调用先单独落盘，再把汇总行追加进 measurements.json（中途崩溃也不丢数据）
        row = {'call': f'calls/{index:04d}.json', **condition, **prefixes, **record['measurement'],
               'transport_status': record['transport']['status'], 'client_first_content_seconds': record['transport']['client_first_content_seconds'],
               'elapsed_seconds': record['transport']['elapsed_seconds']}
        rows.append(row)
        save(out/'measurements.json', rows)
        usage = row['usage'] or {}
        print(f"{service.model} {index}/{len(order)} r{condition['repeat']} {condition['layout']}/{condition['condition']} p{condition['position']}: hit={usage.get('prompt_cache_hit_tokens')} input={usage.get('prompt_tokens')} answer={row['answer_exact']}", flush=True)
    # 【读】全部请求完成 → manifest 标 complete → 审计 → 渲染结果页
    manifest.update(status='complete', completed_at=datetime.now(timezone.utc).isoformat(), requests=len(rows))
    save(out/'manifest.json', manifest)
    from verify_run import verify
    verify(out)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from result_view import render
    render(out)
    print('RUN='+str(out), flush=True)


# 【读】CLI：models（列模型）/ freeze（记录指纹）/ live（跑实验）
def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    models = sub.add_parser('models')
    models.add_argument('--profile', type=Path, default=DEFAULT_PROFILE)
    freeze = sub.add_parser('freeze')
    freeze.add_argument('--profile', type=Path, default=DEFAULT_PROFILE)
    freeze.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('live')
    run.add_argument('--model')
    run.add_argument('--profile', type=Path, default=DEFAULT_PROFILE)
    run.add_argument('--split', choices=['development', 'test'], required=True)
    run.add_argument('--freeze', type=Path)
    args = parser.parse_args()
    # 【读】models 子命令：只列模型不做实验
    if args.command == 'models':
        ChatService.print_models(ChatService(args.profile).discover())
    # 【读】freeze 子命令：把当前指纹写到指定文件，供 test split 校验
    elif args.command == 'freeze':
        save(args.output, {'frozen_at': datetime.now(timezone.utc).isoformat(), 'files': fingerprints(args.profile)})
    else:
        live(args)


if __name__ == '__main__':
    main()
