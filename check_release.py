"""Verify this fixed public release. Does not certify anonymity or legal compliance."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
LOCAL_ONLY = {'.git', '.venv', 'venv', '__pycache__', '.pytest_cache'}


def check(root=ROOT):
    root = Path(root)
    manifest = json.loads((root/'PUBLIC_MANIFEST.json').read_text())
    expected = manifest['files']
    found = {}
    errors = []
    for p in root.rglob('*'):
        relative = p.relative_to(root)
        if any(part in LOCAL_ONLY for part in relative.parts):
            continue
        if p.is_symlink():
            errors.append(f'Symbolic link is not part of the release: {relative.as_posix()}')
        elif p.is_file() and relative.as_posix() != 'PUBLIC_MANIFEST.json':
            found[relative.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name in sorted(set(found)-set(expected)):
        errors.append(f'Unreviewed file: {name}')
    for name in sorted(set(expected)-set(found)):
        errors.append(f'Missing file: {name}')
    for name in sorted(set(found)&set(expected)):
        if found[name] != expected[name]:
            errors.append(f'Changed file: {name}')
    return errors


if __name__ == '__main__':
    issues = check()
    if issues:
        print('\n'.join(issues))
        raise SystemExit(1)
    print('PASS: public release file set and content match the reviewed manifest.')
