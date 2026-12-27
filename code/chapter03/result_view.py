# 【读】文件地图（result_view.py）：把实验产物 measurements.json 渲染成 HTML 结果页（token 色块 / KV 复用对比表 / 前缀缓存命中表）
# 【读】入口：render(folder_or_output)；按 measurements.json 的数据形态自动选模板
# 【读】只做展示，不改任何测量值；数值都来自原始记录
"""Read existing measurements and present them without altering their values."""
import argparse
import html
import json
from pathlib import Path
from statistics import median


# 【读】通用 HTML 表格生成（headers + rows），所有单元格内容经 html.escape
def table(headers, rows):
    esc = lambda x: html.escape(str(x))
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'


# 【读】按 measurements.json 的结构自动判断渲染哪种页面：dict → 分词实验；list → KV 复用或前缀缓存
def render(folder, output=None):
    folder = Path(folder)
    data = json.loads((folder / 'measurements.json').read_text(encoding='utf-8'))
    esc = lambda x: html.escape(str(x))
    parts = []
    # 【读】分支 1：每个 token 一个 <span>，hover（title）显示 token ID
    if isinstance(data, dict):
        title = '文本怎样变成 token'
        # 【读】提示：字节切分可能让原文位置重叠，色块不能直接拼接还原文本
        note = '每个色块对应一个 token 的原文位置。字节切分可能使原文位置重叠；不能直接拼接色块还原文本。'
        for model, samples in data.items():
            for name, item in samples.items():
                tokens = item['body_no_special_tokens']
                spans = ''.join(f'<span title="ID {t["id"]}">{esc(t["source_span"])}</span> ' for t in tokens['tokens'])
                parts.append(f'<section><h2>{esc(model)} · {esc(name)}</h2><p>{esc(item["text"])}</p><p>字符 {item["unicode_codepoints"]} · 正文 token {tokens["count"]} · 消息模板 token {item["chat_template"]["count"]}</p><div class="tokens">{spans}</div></section>')
    else:
        # 【读】分支 2：第一行有 allclose → KV 复用实验；否则前缀缓存实验
        is_kv = bool(data and 'allclose' in data[0])
        title = 'KV 复用的计算结果' if is_kv else '共同前缀与服务缓存'
        note = '数值来自原始测量。耗时受运行环境影响，不能把单次波动当成稳定收益。缺失的服务指标显示为未提供。'
        if is_kv:
            note = '先看两条路径是否在设定容差内一致，再比较耗时。预填充建立缓存，后续计算复用缓存；下表分别汇总两阶段的单次耗时中位数，不能把计时波动当成稳定收益。'
            headers = ['条件','重复','阶段 / 位置','容差检查','完整重算（毫秒）','缓存路径（毫秒）']
            # 【读】KV 复用：每个（条件, 阶段/位置）一行，展示完整重算 vs 缓存路径的毫秒数
            rows = [[r['case_id'],r['repeat'],('预填充' if r['stage']=='prefill' else '继续处理')+' / '+str(r['step']),
                     '通过' if r['allclose'] else '未通过',
                     f"{r['seconds']['full'] * 1000:.3f}",f"{r['seconds']['cached'] * 1000:.3f}"] for r in data]
            # 【读】汇总：按条件+阶段（预填充/后续计算）取中位数，避免单次计时波动误导
            summary=[]
            for case in dict.fromkeys(r['case_id'] for r in data):
                for prefill in [True,False]:
                    group=[r for r in data if r['case_id']==case and (r['stage']=='prefill')==prefill]
                    if group:
                        summary.append([case,'预填充' if prefill else '后续计算',
                            f"{sum(bool(r['allclose']) for r in group)}/{len(group)}",
                            f"{median(r['seconds']['full'] for r in group)*1000:.3f}",
                            f"{median(r['seconds']['cached'] for r in group)*1000:.3f}"])
            parts.append('<section>'+table(['条件','阶段','通过 / 检查数','完整重算（毫秒）','缓存路径（毫秒）'],summary)+'</section>')
        else:
            # 【读】前缀缓存：每个请求一行；从 usage 取命中 token（兼容两种字段名）与回答是否精确
            headers = ['请求','排列','变化条件','命中 token','输入 token','回答检查']
            rows=[]
            for i,r in enumerate(data,1):
                u=r.get('usage') or {}
                hit = u.get('prompt_cache_hit_tokens')
                if hit is None:
                    hit = (u.get('prompt_tokens_details') or {}).get('cached_tokens')
                # 【读】把下游字段值翻译成中文标签（early→变化字段在前 等），缺省显示“未提供”
                layout = {'early':'变化字段在前','late':'稳定资料在前'}.get(r.get('layout'),r.get('layout','未提供'))
                condition = {'repeat':'重复请求','change':'改变字段'}.get(r.get('condition'),r.get('condition','未提供'))
                answer = {True:'通过',False:'未通过',None:'未检查'}.get(r.get('answer_exact'),'未检查')
                rows.append([i,layout,condition,hit if hit is not None else '未提供',u.get('prompt_tokens','未提供'),answer])
        detail=table(headers,rows)
        parts.append('<section><details><summary>查看各位置的原始测量</summary>'+detail+'</details></section>' if is_kv else '<section>'+detail+'</section>')
    # 【读】拼完整 HTML（内联样式）写盘
    text='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>body{font:17px/1.7 system-ui;background:#f4f6f2;color:#18352e;margin:0}main{max-width:1050px;margin:40px auto;padding:0 20px}section{padding:22px;background:white;border:1px solid #dae2d7;border-radius:15px;margin:18px 0}h1{font-size:28px}h2{font-size:19px}.tokens span{display:inline-block;padding:4px 8px;margin:3px;background:#e8eff8;border-radius:5px;white-space:pre-wrap}.tokens span:nth-child(even){background:#e9f2e4}p,td{overflow-wrap:anywhere}.scroll{overflow:auto}td,th{border-bottom:1px solid #dce3db;text-align:left;padding:10px;min-width:70px}table{border-collapse:collapse;width:100%}</style><main><h1>'+title+'</h1><p>'+note+'</p>'+''.join(parts)+'</main></html>'
    dest=Path(output) if output else folder/'experience.html'
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(text,encoding='utf-8')
    print('打开结果页：',dest.resolve())

if __name__ == '__main__':
    # 【读】命令行入口：python result_view.py <run目录> [--output 路径]
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args();render(args.folder,args.output)
