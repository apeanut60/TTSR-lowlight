"""Epoch commit protocol ``last_authoritative_v1``.

``checkpoint_last.pt`` is the commit point. Train and val JSON, best, and
optional epoch snapshots are derived from that pack. A failure before the
atomic last save leaves the previous last in place. A failure after it
stops the process so the next epoch is not trained, and resume rebuilds
the missing derivatives from the committed pack.

This covers the interrupt points exercised by the recovery tests. It is not
a claim about arbitrary filesystems or power loss.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime

from block_amend_ckpt import atomic_torch_save, load_local_checkpoint


EPOCH_COMMIT_PROTOCOL = 'last_authoritative_v1'
_TRAIN_NAME = re.compile(r'^train_metrics_ep(\d+)\.json$')
_VAL_NAME = re.compile(r'^val_metrics_ep(\d+)\.json$')


def new_epoch_commit_id() -> str:
    """Identity for one committed epoch.

    ``uuid4`` reads the OS entropy pool. It does not draw from the Python,
    NumPy, or Torch RNGs used by training.
    """
    import uuid
    return uuid.uuid4().hex


def raise_commit_fault(point: str) -> None:
    fault = os.environ.get('BLOCK_AMEND_COMMIT_FAULT', '')
    if fault and fault == point:
        raise RuntimeError('injected commit fault: %s' % point)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json_number(value):
    # Same bits the JSON writer would store. No tolerance.
    return json.loads(json.dumps(value))


def canonicalize(value):
    """Semantic JSON value. Key order and indentation are not part of it."""
    if isinstance(value, dict):
        return {str(key): canonicalize(value[key]) for key in value}
    if isinstance(value, (list, tuple)):
        return [canonicalize(item) for item in value]
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if value != value or value in (float('inf'), float('-inf')):
            raise ValueError('non-finite metric cannot be committed')
        return _json_number(value)
    if isinstance(value, str):
        return value
    # numpy scalars
    name = type(value).__name__
    if name in ('float64', 'float32', 'float16'):
        return canonicalize(float(value))
    if name in ('int64', 'int32', 'int16'):
        return int(value)
    raise TypeError('unsupported metric value %r' % (type(value).__name__,))


def json_safe(value):
    """Plain JSON types for a checkpoint field."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return float(value)
    name = type(value).__name__
    if name in ('float64', 'float32', 'float16'):
        return float(value)
    if name in ('int64', 'int32', 'int16'):
        return int(value)
    raise TypeError('checkpoint metric is not JSON-safe (%s)' % name)


def write_json_idempotent(path: str, record) -> str:
    """Write ``record`` unless the same semantic JSON is already there.

    A same path with different run, epoch, step, commit id, or metrics is
    refused. The existing bytes are left in place.
    """
    body = canonicalize(json_safe(record))
    if os.path.isfile(path):
        with open(path) as handle:
            existing = json.load(handle)
        if canonicalize(existing) == body:
            return path
        raise RuntimeError(
            'Refusing to overwrite %s: the existing record conflicts with '
            'the committed epoch (run_id, epoch, global_step, commit_id, or '
            'metrics). The file was not replaced.'
            % path)
    directory = os.path.dirname(path) or '.'
    os.makedirs(directory, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as handle:
        json.dump(body, handle, indent=2, allow_nan=False, sort_keys=True)
        handle.write('\n')
    os.replace(tmp, path)
    return path


def train_record_from_pack(pack: dict) -> dict:
    metrics = pack.get('epoch_metrics')
    if not isinstance(metrics, dict):
        return None
    record = json_safe(metrics)
    record['epoch_commit_protocol'] = pack.get('epoch_commit_protocol')
    record['epoch_commit_id'] = pack.get('epoch_commit_id')
    return record


def val_record_from_pack(pack: dict):
    if 'validation_summary' not in pack or pack.get('validation_summary') is None:
        return None
    return {
        'epoch_commit_protocol': pack.get('epoch_commit_protocol'),
        'epoch_commit_id': pack.get('epoch_commit_id'),
        'run_id': pack.get('run_id'),
        'epoch': int(pack['epoch']),
        'global_step': int(pack.get('global_step', 0)),
        'validation_summary': json_safe(pack['validation_summary']),
    }


def publish_committed_json(save_dir: str, pack: dict, *, allow_fault: bool = True) -> None:
    """Write the JSON derived from a pack whose last save already succeeded."""
    train_record = train_record_from_pack(pack)
    if train_record is None:
        raise RuntimeError(
            'committed pack has no epoch_metrics to publish')
    epoch = int(pack['epoch'])
    train_path = os.path.join(save_dir, 'train_metrics_ep%05d.json' % epoch)
    write_json_idempotent(train_path, train_record)
    if allow_fault:
        raise_commit_fault('after_train_json')
    val_record = val_record_from_pack(pack)
    val_path = os.path.join(save_dir, 'val_metrics_ep%05d.json' % epoch)
    if val_record is None:
        if os.path.isfile(val_path):
            raise RuntimeError(
                '%s exists but the committed pack did not validate this epoch'
                % val_path)
        return
    write_json_idempotent(val_path, val_record)


def _log(logger, message: str) -> None:
    if logger is not None:
        logger.info(message)
    else:
        print(message, flush=True)


def _load_json(path: str):
    with open(path) as handle:
        return json.load(handle)


def _same_path(left: str, right: str) -> bool:
    return os.path.realpath(left) == os.path.realpath(right)


def _run_of(record) -> str:
    if not isinstance(record, dict):
        return ''
    return str(record.get('run_id') or '')


def _archive_orphan(save_dir, path, reason, pack, resume_path) -> str:
    """Move one structured file, keeping its original bytes."""
    original = open(path, 'rb').read()
    digest = hashlib.sha256(original).hexdigest()
    root = os.path.join(save_dir, 'recovery_orphans')
    os.makedirs(root, exist_ok=True)
    dest_dir = os.path.join(root, digest[:16])
    suffix = 0
    while os.path.exists(dest_dir):
        suffix += 1
        dest_dir = os.path.join(root, '%s_%d' % (digest[:16], suffix))
    os.makedirs(dest_dir)
    dest = os.path.join(dest_dir, os.path.basename(path))
    with open(dest, 'wb') as handle:
        handle.write(original)
    if open(dest, 'rb').read() != original:
        raise RuntimeError('orphan archive changed bytes for %s' % path)
    record = {
        'original_path': os.path.abspath(path),
        'sha256': digest,
        'reason': reason,
        'resume_base': {
            'path': os.path.abspath(resume_path),
            'sha256': sha256_file(resume_path),
            'epoch': int(pack['epoch']),
            'run_id': pack.get('run_id'),
        },
        'archived_at': datetime.utcnow().isoformat() + 'Z',
    }
    with open(os.path.join(dest_dir, 'archive_record.json'), 'w') as handle:
        json.dump(record, handle, indent=2)
        handle.write('\n')
    os.remove(path)
    return dest_dir


def _classified_metrics(save_dir):
    """Recognized train/val JSON only. Other files stay where they are."""
    found = []
    if not os.path.isdir(save_dir):
        return found
    for name in sorted(os.listdir(save_dir)):
        match = _TRAIN_NAME.match(name) or _VAL_NAME.match(name)
        if not match:
            continue
        path = os.path.join(save_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            payload = _load_json(path)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                'Refusing to archive %s: it is not readable JSON (%s).'
                % (path, exc))
        if not isinstance(payload, dict) or 'epoch' not in payload:
            raise RuntimeError(
                'Refusing to archive %s: epoch record is not recognizable.'
                % path)
        file_epoch = int(match.group(1))
        if int(payload['epoch']) != file_epoch:
            raise RuntimeError(
                'Refusing to archive %s: filename epoch %s and contents '
                'epoch %s disagree.' % (path, file_epoch, payload['epoch']))
        found.append((file_epoch, path, payload))
    return found


def _refuse_rollback(save_dir, pack, resume_path) -> None:
    last_path = os.path.join(save_dir, 'checkpoint_last.pt')
    resume_epoch = int(pack['epoch'])
    run_id = str(pack.get('run_id') or '')
    points_at_last = os.path.isfile(last_path) and _same_path(resume_path, last_path)
    if os.path.isfile(last_path) and not points_at_last:
        disk = load_local_checkpoint(last_path)
        disk_run = str(disk.get('run_id') or '')
        if disk_run and run_id and disk_run != run_id:
            raise RuntimeError(
                'checkpoint_last.pt run_id=%s does not match the resume pack '
                'run_id=%s. Refusing to archive or roll this directory back.'
                % (disk_run, run_id))
        if int(disk.get('epoch', -1)) > resume_epoch and disk_run == run_id:
            raise RuntimeError(
                'Refusing to roll this run back in place from checkpoint_last '
                'epoch %s to %s. Later records were not archived. Continue '
                'from checkpoint_last.pt, or start an explicit derived run.'
                % (disk.get('epoch'), resume_epoch))
    ahead = []
    for epoch, path, payload in _classified_metrics(save_dir):
        payload_run = _run_of(payload)
        if not payload_run:
            if epoch >= resume_epoch:
                raise RuntimeError(
                    'Refusing to archive %s: it has no run_id, so it is not an '
                    'identified product of this run.' % path)
            continue
        if payload_run != run_id:
            raise RuntimeError(
                'Refusing to archive or overwrite %s: run_id %s is not resume '
                'run %s.' % (path, payload_run, run_id))
        if epoch > resume_epoch:
            ahead.append(path)
    if ahead and not points_at_last:
        raise RuntimeError(
            'Refusing to resume an older snapshot in this run directory. '
            'Later records %s were not archived. Continue from '
            'checkpoint_last.pt, or start an explicit derived run.'
            % ahead)


def _archive_ahead(save_dir, pack, resume_path, logger) -> list:
    moved = []
    resume_epoch = int(pack['epoch'])
    run_id = str(pack.get('run_id') or '')
    for epoch, path, payload in list(_classified_metrics(save_dir)):
        if epoch <= resume_epoch:
            continue
        if _run_of(payload) != run_id:
            raise RuntimeError(
                'Refusing to archive %s: run_id does not match the resume pack.'
                % path)
        dest = _archive_orphan(
            save_dir, path,
            'uncommitted structured record ahead of checkpoint_last epoch %d'
            % resume_epoch,
            pack, resume_path)
        moved.append(dest)
        _log(logger, 'Archived uncommitted record %s -> %s' % (path, dest))
    return moved


def _historical_marker(pack) -> dict:
    return {
        'epoch': int(pack['epoch']),
        'run_id': pack.get('run_id'),
        'global_step': int(pack.get('global_step', 0)),
        'historical_metrics': 'not_recorded',
        'epoch_commit_protocol': None,
        'note': (
            'This checkpoint has no embedded epoch_metrics. The missing '
            'statistics were not reconstructed and were not invented.'),
    }


def _publish_or_keep_historical(save_dir, pack, logger) -> None:
    epoch = int(pack['epoch'])
    train_path = os.path.join(save_dir, 'train_metrics_ep%05d.json' % epoch)
    if isinstance(pack.get('epoch_metrics'), dict):
        publish_committed_json(save_dir, pack, allow_fault=False)
        _log(logger, 'Epoch %d JSON matches the committed pack' % epoch)
        return
    marker = _historical_marker(pack)
    if os.path.isfile(train_path):
        existing = _load_json(train_path)
        if _run_of(existing) and _run_of(existing) != str(pack.get('run_id') or ''):
            raise RuntimeError(
                '%s run_id conflicts with the resume pack. It was not replaced.'
                % train_path)
        if int(existing.get('epoch', -1)) != epoch:
            raise RuntimeError(
                '%s epoch conflicts with checkpoint_last. It was not replaced.'
                % train_path)
        if 'global_step' in existing and int(existing['global_step']) != int(pack.get('global_step', 0)):
            raise RuntimeError(
                '%s global_step conflicts with checkpoint_last. It was not replaced.'
                % train_path)
        _log(logger,
             'Epoch %d metrics were not embedded in the checkpoint. The '
             'existing log was kept and was not reconstructed.' % epoch)
        return
    write_json_idempotent(train_path, marker)
    _log(logger,
         'Epoch %d has no embedded metrics. Marked historical_metrics='
         'not_recorded. Statistics were not invented.' % epoch)


def _psnr(value) -> float:
    return float(canonicalize(float(value)))


def _best_matches(disk, pack, epoch: int) -> bool:
    if not isinstance(disk, dict):
        return False
    if int(disk.get('epoch', -1)) != int(epoch):
        return False
    disk_run = str(disk.get('run_id') or '')
    pack_run = str(pack.get('run_id') or '')
    if disk_run and pack_run and disk_run != pack_run:
        return False
    return _psnr(disk.get('best_val_psnr', -1)) == _psnr(pack.get('best_val_psnr', -1))


def _coordinate_best(save_dir, pack, logger) -> None:
    best_path = os.path.join(save_dir, 'checkpoint_best_val_psnr.pt')
    best_epoch = int(pack.get('best_epoch') or 0)
    epoch = int(pack['epoch'])
    best_psnr = float(pack.get('best_val_psnr', -1))
    disk = load_local_checkpoint(best_path) if os.path.isfile(best_path) else None
    if disk is not None:
        disk_run = str(disk.get('run_id') or '')
        pack_run = str(pack.get('run_id') or '')
        if disk_run and pack_run and disk_run != pack_run:
            raise RuntimeError(
                'best checkpoint run_id=%s does not match resume run_id=%s'
                % (disk_run, pack_run))
        disk_epoch = int(disk.get('epoch', -1))
        disk_psnr = float(disk.get('best_val_psnr', -1))
        if disk_epoch > epoch or _psnr(disk_psnr) > _psnr(best_psnr):
            raise RuntimeError(
                'On-disk best is ahead of checkpoint_last (best epoch %s '
                'psnr %.6f, last epoch %s records best epoch %s psnr %.6f). '
                'The better best was not overwritten and training was not '
                'rolled forward or back.'
                % (disk_epoch, disk_psnr, epoch, best_epoch, best_psnr))
    if best_epoch <= 0:
        if disk is not None and int(disk.get('epoch', -1)) > 0 and float(disk.get('best_val_psnr', -1)) >= 0:
            raise RuntimeError(
                'checkpoint_last has no best, but %s is a completed best. '
                'It was not deleted or relabeled.' % best_path)
        _log(logger, 'No committed best yet; none was invented.')
        return
    if best_epoch == epoch:
        if disk is not None and _best_matches(disk, pack, epoch):
            _log(logger, 'best already matches committed epoch %d' % epoch)
            return
        if disk is not None:
            disk_epoch = int(disk.get('epoch', -1))
            disk_run = str(disk.get('run_id') or '')
            pack_run = str(pack.get('run_id') or '')
            same_run = (not disk_run) or disk_run == pack_run
            if not (same_run and disk_epoch < epoch):
                raise RuntimeError(
                    'best file does not match committed best epoch %d and is '
                    'not an earlier checkpoint of this run.' % epoch)
        atomic_torch_save(pack, best_path)
        _log(logger, 'Rewrote best from committed last (epoch %d)' % epoch)
        return
    # best_epoch < epoch: last's current weights are a later epoch.
    if disk is not None and _best_matches(disk, pack, best_epoch):
        _log(logger, 'best epoch %d is present' % best_epoch)
        return
    snap_path = os.path.join(save_dir, 'checkpoint_epoch_%04d.pt' % best_epoch)
    if os.path.isfile(snap_path):
        snap = load_local_checkpoint(snap_path)
        snap_run = str(snap.get('run_id') or '')
        pack_run = str(pack.get('run_id') or '')
        if int(snap.get('epoch', -1)) == best_epoch and snap_run == pack_run and _psnr(snap.get('best_val_psnr', -1)) == _psnr(best_psnr):
            atomic_torch_save(snap, best_path)
            _log(logger, 'Restored best epoch %d from %s' % (best_epoch, snap_path))
            return
    raise RuntimeError(
        'checkpoint_last records best_epoch %d, earlier than last epoch %d, '
        'and neither checkpoint_best_val_psnr.pt nor checkpoint_epoch_%04d.pt '
        'can be verified as that best. The current weights were not labeled '
        'as the missing best.'
        % (best_epoch, epoch, best_epoch))


def reconcile_committed_epoch(save_dir: str, pack: dict, resume_path: str, logger=None) -> dict:
    """Align JSON and best with the pack that will be resumed.

    Call this before the next training iterator is created. Only this run's
    recognized train/val JSON and best are considered.
    """
    if not isinstance(pack, dict) or 'epoch' not in pack:
        raise RuntimeError('resume pack has no epoch')
    if not resume_path or not os.path.isfile(resume_path):
        raise RuntimeError('resume checkpoint is missing: %s' % resume_path)
    _refuse_rollback(save_dir, pack, resume_path)
    last_path = os.path.join(save_dir, 'checkpoint_last.pt')
    if not (os.path.isfile(last_path) and _same_path(resume_path, last_path)):
        # An older snapshot of this same epoch is not a license to delete
        # later logs. Ahead logs were already refused. Nothing is archived.
        archived = []
    else:
        archived = _archive_ahead(save_dir, pack, resume_path, logger)
    _coordinate_best(save_dir, pack, logger)
    _publish_or_keep_historical(save_dir, pack, logger)
    return {'archived': archived}
