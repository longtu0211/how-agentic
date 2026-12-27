# 【读】文件地图（experience_report.py）：把一次运行的结果卡片拼成单文件 HTML（experience.html），原始证据放在可展开的 <details> 里
# 【读】入口：write_report(output, title, panels)，panels 每项 = {title, note, text, details}
# 【读】安全：先 html.escape 再用 markdown 渲染；页面 CSP 禁止一切外部资源
"""将实际回答和文件并排呈现；原始交互可展开查看。"""
import html
import json
import markdown

# 【读】panels 每项一块卡片：text 走 markdown 渲染，details 是折叠的原始 JSON 证据
def write_report(output, title, panels):
    # 【Py】lambda 写单行小函数（≈ Java 的匿名函数/lambda）；这里等价于局部 html.escape 工具
    def esc(value): return html.escape(str(value))
    cards = []
    for item in panels:
        # 【读】顺序要点：先 html.escape 再 markdown.markdown，防止模型输出里的 HTML 被浏览器执行为标签
        details = esc(json.dumps(item.get("details", {}), ensure_ascii=False, indent=2))
        cards.append(f'<section><h2>{esc(item["title"])}</h2><p>{esc(item.get("note", ""))}</p>'
                     f'<div class="document">{markdown.markdown(esc(item.get("text", "")), extensions=["tables", "fenced_code"])}</div><details><summary>查看实际输入与依据</summary>'
                     f'<pre>{details}</pre></details></section>')
    # 【读】CSP：default-src 'none'; style-src 'unsafe-inline' → 报告页不允许加载任何外部资源，只能内联样式
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src &apos;none&apos;; style-src &apos;unsafe-inline&apos;"><meta name="viewport" content="width=device-width,initial-scale=1">'
    page += f'<title>{esc(title)}</title><style>body{{margin:0;background:#f5f6f1;color:#18352e;font:17px/1.75 system-ui}}main{{max-width:1160px;margin:48px auto;padding:0 24px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:24px}}section{{background:white;border:1px solid #d5dfd5;border-radius:18px;padding:26px;min-width:0}}h1{{font-size:30px}}h2{{font-size:22px}}pre{{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;max-height:580px;overflow:auto}}details pre{{font-size:13px}}.document{{max-height:580px;overflow:auto;font-size:16px}}.document h1{{font-size:20px}}.document h2{{font-size:18px}}.document table{{font-size:13px;border-collapse:collapse;display:block;overflow:auto}}td,th{{border:1px solid #d5dfd5;padding:8px}}.document p{{color:inherit}}summary{{cursor:pointer;color:#39765f}}p{{color:#61756e}}</style>'
    page += f'<main><h1>{esc(title)}</h1><p>下面呈现本次实际运行的结果。展开各项可查看交互和依据。</p><div class="grid">'+''.join(cards)+'</div></main></html>'
    (output / "experience.html").write_text(page, encoding="utf-8")


# 【读】只记录异常类型名（含 ExceptionGroup 递归展开）；不输出第三方异常原文，避免带出凭据
def error_kind(exc):
    """只记录异常类型，不输出可能带凭据的第三方异常原文。"""
    # 【Py】getattr(obj, name, default) 取属性，不存在给默认值（≈ Java 反射取值 + 判空）；exceptions 是 ExceptionGroup 的子异常元组
    children = getattr(exc, "exceptions", ())
    return ", ".join(error_kind(child) for child in children) if children else type(exc).__name__
