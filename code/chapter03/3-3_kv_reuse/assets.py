# 【读】文件地图（3-3 assets.py）：模型资产准备 —— 列出本地固定的模型 profile，按需下载并校验 safetensors 资产（不会自动升级到新版本）
# 【读】profile 来源 models.json：repo_id / revision（固定 40 位 SHA）/ 文件清单 / 权重 sha256
# 【读】读法：main() 的 list / prepare → prepare() 下载校验 → validate() 复核
"""List pinned local profiles; download only explicitly selected safetensors assets."""
import argparse
import hashlib
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


# 【读】分块读文件算 sha256（每块 1MB），大模型权重不会一次性读进内存
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): digest.update(block)
    return digest.hexdigest()


# 【读】取 profile 名并校验：只允许安全字符、revision 必须是完整 40 位 SHA（不跟随分支名，防上游偷偷变版本）
def profile(name):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', name): raise ValueError('Invalid profile name')
    value = read(ROOT/'models.json')['profiles'][name]
    if not re.fullmatch(r'[0-9a-f]{40}', value['revision']): raise ValueError('Pin a complete revision SHA')
    return value


def folder(name):
    return ROOT/'assets'/name/profile(name)['revision']


# 【读】查 Hugging Face API 的仓库信息：siblings 里每个文件带 size / lfs sha256 / git blob id
def remote_meta(p, revision):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{p['repo_id']}/revision/{revision}?blobs=true", timeout=60) as r:
        return json.load(r)


# 【读】校验本地资产：manifest 身份与 profile 一致、文件集合一致、每个文件 sha256 一致、权重 sha256 与 profile 记录一致
def validate(name):
    p, out = profile(name), folder(name)
    manifest = read(out/'asset_manifest.json')
    assert manifest['repo_id'] == p['repo_id'] and manifest['revision'] == p['revision']
    assert set(manifest['files']) == set(p['files'])
    for name_, details in manifest['files'].items():
        assert sha(out/name_) == details['sha256'], 'Asset mismatch: '+name_
    assert manifest['files']['model.safetensors']['sha256'] == p['weight_sha256']
    return manifest


# 【读】prepare：只下载 profile 列出的文件；已有文件先比对大小/哈希，匹配就跳过不重复下载
def prepare(name):
    p = profile(name)
    meta = remote_meta(p, p['revision'])
    assert meta['sha'] == p['revision']
    available = {entry['rfilename']: entry for entry in meta['siblings']}
    out = folder(name); out.mkdir(parents=True, exist_ok=True)
    manifest = {'repo_id': p['repo_id'], 'revision': p['revision'], 'prepared_at': datetime.now(timezone.utc).isoformat(), 'files': {}}
    # 【读】只允许仓库根目录的数据文件：拒绝路径分隔符、.bin、.py（防路径穿越和下载可执行代码）
    for filename in p['files']:
        if '/' in filename or '\\' in filename or filename.endswith(('.bin', '.py')): raise ValueError('Only named root data assets allowed')
        expected = available[filename]
        path = out/filename
        # 【读】matches：大小一致，并且 LFS 文件比 lfs.sha256 / 普通文件按 git blob sha1 规则算指纹
        def matches(candidate):
            if not candidate.exists() or candidate.stat().st_size != expected['size']: return False
            if expected.get('lfs'): return sha(candidate) == expected['lfs']['sha256']
            data = candidate.read_bytes()
            return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest() == expected['blobId']
        if not matches(path):
            url = f"https://huggingface.co/{p['repo_id']}/resolve/{p['revision']}/{filename}"
            # 【读】先下载到 .partial 临时文件 → 校验哈希 → 原子 rename；manifest 记录 sha256/size/git_blob
            temporary = path.with_suffix(path.suffix+'.partial')
            with urllib.request.urlopen(url, timeout=90) as response, temporary.open('wb') as dest:
                while block := response.read(1024*1024): dest.write(block)
            if not matches(temporary): raise ValueError('Downloaded asset hash mismatch: '+filename)
            temporary.replace(path)
        manifest['files'][filename] = {'sha256': sha(path), 'size': path.stat().st_size, 'git_blob': expected['blobId']}
        print('Verified '+filename, flush=True)
    # 【读】写完 asset_manifest.json 后再 validate 一遍，确保落盘内容与下载结果一致
    save(out/'asset_manifest.json', manifest)
    validate(name)
    print('ASSETS='+str(out), flush=True)


# 【读】CLI：list [--online] 列出 profile 与本地是否已有资产；prepare --model <name> 下载
def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    listing = sub.add_parser('list'); listing.add_argument('--online', action='store_true')
    prep = sub.add_parser('prepare'); prep.add_argument('--model', required=True)
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args.model)
    else:
        for name, p in read(ROOT/'models.json')['profiles'].items():
            row = {'profile': name, **p, 'assets_present': (folder(name)/'asset_manifest.json').exists()}
            if args.online: row['current_repository_head'] = remote_meta(p, 'main')['sha']
            print(json.dumps(row, ensure_ascii=False))
        # 【读】提示：仓库当前最新提交与实验固定版本分开显示，实验不会自动升级模型
        print('当前仓库提交与本实验固定版本分别显示；不会自动升级或替换模型。')


if __name__ == '__main__': main()
