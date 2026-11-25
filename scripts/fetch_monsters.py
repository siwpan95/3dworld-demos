# -*- coding: utf-8 -*-
"""按清单下载/校验 B 档怪物 GLB 资产（CC0，不入库）。

用法::

    python scripts/fetch_monsters.py --list
    python scripts/fetch_monsters.py                  # 下载缺失项
    python scripts/fetch_monsters.py --check          # 只校验缓存，不联网
    python scripts/fetch_monsters.py --only orc_legionary,tomb_mummy
    python scripts/fetch_monsters.py --force          # 重新下载
    python scripts/fetch_monsters.py --manual         # 看 KayKit 手工包说明

资产默认落到 ``assets/monsters/cache/``（已 gitignore）；仓库只保留
``assets/monsters/manifest.json`` 的 URL / SHA-256 / 许可记录。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / 'assets' / 'monsters' / 'manifest.json'
UA = 'world3d-demos-monster-fetch/1.0'


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    if data.get('schema') != 1:
        raise SystemExit(f'[manifest] 不支持的 schema: {data.get("schema")!r}')
    return data


def selected(manifest: dict, only: str | None) -> list[dict]:
    monsters = manifest.get('monsters', [])
    if not only or only == 'all':
        return monsters
    wanted = {s.strip() for s in only.split(',') if s.strip()}
    found = [m for m in monsters if m.get('id') in wanted]
    missing = wanted - {m['id'] for m in found}
    if missing:
        raise SystemExit(f'[manifest] 未知怪物 id: {sorted(missing)}')
    return found


def verify_bytes(data: bytes, meta: dict) -> list[str]:
    errs = []
    if data[:4] != b'glTF':
        errs.append(f'magic={data[:4]!r} (expect b"glTF")')
    if 'bytes' in meta and len(data) != int(meta['bytes']):
        errs.append(f'size={len(data)} (expect {meta["bytes"]})')
    digest = sha256_bytes(data)
    if digest.lower() != str(meta.get('sha256', '')).lower():
        errs.append(f'sha256={digest} (expect {meta.get("sha256")})')
    return errs


def verify_file(path: Path, meta: dict) -> list[str]:
    if not path.is_file():
        return ['missing']
    return verify_bytes(path.read_bytes(), meta)


def download(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def write_licenses(dest: Path, manifest: dict, monsters: list[dict]):
    lines = [
        'B 档怪物资产许可记录',
        '=' * 40,
        '由 scripts/fetch_monsters.py 生成；原始 GLB 不随仓库分发。',
        '',
    ]
    for key, src in manifest.get('sources', {}).items():
        lines.append(f'[{key}] license={src.get("license")}  '
                     f'url={src.get("pack_url") or src.get("manifest") or ""}')
        if src.get('note'):
            lines.append(f'  note: {src["note"]}')
    lines.append('')
    lines.append('模型:')
    for m in monsters:
        lines.append(f'- {m["id"]}: {m.get("name")}  source={m.get("source")}  '
                     f'license={manifest["sources"].get(m.get("source", ""), {}).get("license")}')
        lines.append(f'  url={m.get("url")}')
        lines.append(f'  sha256={m.get("sha256")}  bytes={m.get("bytes")}')
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'LICENSES.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    ap.add_argument('--dest', default=None, help='默认取 manifest.cache')
    ap.add_argument('--only', default=None, help='逗号分隔的怪物 id')
    ap.add_argument('--force', action='store_true', help='已存在也重新下载')
    ap.add_argument('--check', action='store_true', help='只校验，不联网')
    ap.add_argument('--list', action='store_true', help='列出清单')
    ap.add_argument('--manual', action='store_true', help='列出手工包说明')
    ap.add_argument('--timeout', type=float, default=60.0)
    args = ap.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise SystemExit(f'[manifest] 不存在: {manifest_path}')
    manifest = load_manifest(manifest_path)
    monsters = selected(manifest, args.only)
    dest = Path(args.dest) if args.dest else (ROOT / manifest['cache'])

    if args.list:
        print(f'{"id":22} {"tier":8} {"role":10} {"bytes":>8}  name')
        for m in monsters:
            print(f'{m["id"]:22} {m.get("tier", ""):8} {m.get("role", ""):10} '
                  f'{int(m.get("bytes", 0)):8d}  {m.get("name", "")}')
        print(f'\n共 {len(monsters)} 项；缓存目录: {dest}')
        return 0

    if args.manual:
        for key, src in manifest.get('sources', {}).items():
            if src.get('mode') == 'manual_zip':
                print(f'[{key}] {src.get("pack_url")}')
                print(f'  license={src.get("license")} sha256={src.get("zip_sha256")}')
                print(f'  {src.get("note")}')
        return 0

    print(f'[fetch] manifest={manifest_path}')
    print(f'[fetch] dest={dest}  items={len(monsters)}  check={args.check}')
    errors = []
    for m in monsters:
        path = dest / m['file']
        if path.exists() and not args.force:
            errs = verify_file(path, m)
            if not errs:
                print(f'  OK   {m["id"]:22} {path.name}')
                continue
            if args.check:
                errors.append((m['id'], errs))
                print(f'  FAIL {m["id"]:22} {"; ".join(errs)}')
                continue
            raise SystemExit(f'[fetch] {path} 已存在但校验失败，用 --force 覆盖: {errs}')
        if args.check:
            errors.append((m['id'], ['missing']))
            print(f'  MISS {m["id"]:22} {path.name}')
            continue
        try:
            data = download(m['url'], args.timeout)
        except Exception as exc:                            # noqa: BLE001
            errors.append((m['id'], [f'download: {type(exc).__name__}: {exc}']))
            print(f'  ERR  {m["id"]:22} {exc}')
            continue
        errs = verify_bytes(data, m)
        if errs:
            errors.append((m['id'], errs))
            print(f'  FAIL {m["id"]:22} {"; ".join(errs)}')
            continue
        dest.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_bytes(data)
        os.replace(tmp, path)
        print(f'  GET  {m["id"]:22} {path.name}  {len(data)} B')

    if not args.check:
        write_licenses(dest, manifest, monsters)
        print(f'[fetch] licenses -> {dest / "LICENSES.txt"}')

    if errors:
        print(f'[fetch] {len(errors)} 项失败:', file=sys.stderr)
        for mid, errs in errors:
            print(f'  - {mid}: {"; ".join(errs)}', file=sys.stderr)
        return 1
    print(f'[fetch] ALL_OK ({len(monsters)} items)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
