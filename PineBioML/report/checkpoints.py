"""Atomic checkpoints containing only already validated report blocks."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


class CheckpointError(ValueError):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def load_checkpoint(path, fingerprint, categories, compatible_fingerprints=()):
    path = Path(path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        blocks = data['blocks']
        if data['version'] != 1 or data['fingerprint'] not in (fingerprint, *compatible_fingerprints):
            raise CheckpointError('Checkpoint does not match the current inputs, sources, model or code; omit --resume to start a new run.')
        if not isinstance(blocks, dict) or list(blocks) != list(categories)[:len(blocks)]:
            raise CheckpointError('Checkpoint question order is invalid; omit --resume to start a new run.')
        if set(data['block_hashes']) != set(blocks):
            raise CheckpointError('Checkpoint block integrity check failed.')
        for category, block in blocks.items():
            if not isinstance(block, dict) or digest(block) != data['block_hashes'][category]:
                raise CheckpointError('Checkpoint block integrity check failed.')
        return blocks
    except (OSError, ValueError, KeyError, TypeError) as error:
        if isinstance(error, CheckpointError):
            raise
        raise CheckpointError('Checkpoint is unreadable or incomplete; omit --resume to start a new run.') from None


def save_checkpoint(path, fingerprint, blocks):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = dict(version=1, fingerprint=fingerprint, blocks=blocks,
                   block_hashes={category: digest(block) for category, block in blocks.items()})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name+'.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(content, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
