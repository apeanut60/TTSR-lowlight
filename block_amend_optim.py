"""Optimizer identity for block-amend checkpoints.

Adam restores moments by position. Legacy packs saved before an
``optimizer_param_manifest`` therefore need an explicit, tested name order.
A shape-only match against more than one known order is refused.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch


MANIFEST_VERSION = 1

# Top-level MainNet children, in the order that commit registered them.
LEGACY_B122247_CHILDREN = (
    'SFE', 'down1', 'down2', 'skip_e1', 'skip_e0',
    'conv11_head', 'RB11', 'conv11_tail',
    'conv22_head', 'ex12', 'RB21', 'RB22', 'conv21_tail', 'conv22_tail',
    'conv33_head', 'ex123', 'RB31', 'RB32', 'RB33',
    'conv31_tail', 'conv32_tail', 'conv33_tail',
    'illumination_estimator', 'spatial_gain',
    'coarse_freq_block', 'middle_freq_block',
    'merge_tail', 'global_illum_head', 'ref_illum',
)
# 774701e registered the shared heads before the legacy RB groups.
LEGACY_774701E_CHILDREN = (
    'SFE', 'down1', 'down2', 'skip_e1', 'skip_e0',
    'conv11_head', 'conv22_head', 'ex12', 'conv33_head', 'ex123',
    'RB11', 'conv11_tail', 'RB21', 'RB22', 'conv21_tail', 'conv22_tail',
    'RB31', 'RB32', 'RB33', 'conv31_tail', 'conv32_tail', 'conv33_tail',
    'coarse_freq_block', 'middle_freq_block',
    'illumination_estimator', 'spatial_gain',
    'merge_tail', 'global_illum_head', 'ref_illum',
)
FGRG_774701E_CHILDREN = (
    'SFE', 'down1', 'down2', 'skip_e1', 'skip_e0',
    'conv11_head', 'conv22_head', 'ex12', 'conv33_head', 'ex123',
    'fgrg11', 'fgrg21', 'fgrg22', 'fgrg31', 'fgrg32', 'fgrg33',
    'spatial_gain',
    'merge_tail', 'global_illum_head', 'ref_illum',
)

PROFILE_LEGACY_B122247 = 'legacy_b122247'
PROFILE_LEGACY_774701E = 'legacy_774701e_reordered'
PROFILE_FGRG_774701E = 'fgrg_774701e'


def _strip_module(name: str) -> str:
    name = str(name)
    return name[len('module.'):] if name.startswith('module.') else name


def _role_for_group(index: int, width: int) -> str:
    if index == 0:
        return 'MainNet'
    if index == 1 and width >= 2:
        return 'RefCorrection'
    return 'LTE'


def optimizer_param_manifest(model, opt) -> Dict:
    """Names in each live optimizer group, in ``param_groups`` order."""
    by_id = {}
    for name, param in model.named_parameters():
        name = _strip_module(name)
        if id(param) in by_id:
            raise RuntimeError('parameter %s is registered twice' % name)
        by_id[id(param)] = name
    groups = []
    seen = set()
    for index, group in enumerate(opt.param_groups):
        names = []
        shapes = []
        for param in group['params']:
            if id(param) not in by_id:
                raise RuntimeError(
                    'optimizer parameter is not in model.named_parameters()')
            name = by_id[id(param)]
            if name in seen:
                raise RuntimeError('parameter %s is in more than one group' % name)
            seen.add(name)
            names.append(name)
            shapes.append([int(s) for s in param.shape])
        role = group.get('role') or _role_for_group(index, len(opt.param_groups))
        groups.append({'role': role, 'names': names, 'shapes': shapes})
    return {'version': MANIFEST_VERSION, 'groups': groups}


def _child_names(module, child_order: Sequence[str], trainable_only: bool):
    buckets = {child: [] for child in child_order}
    extra = []
    for name, param in module.named_parameters():
        name = _strip_module(name)
        if trainable_only and not param.requires_grad:
            continue
        top = name.split('.', 1)[0]
        if top not in buckets:
            extra.append(name)
            continue
        buckets[top].append((name, tuple(int(s) for s in param.shape)))
    if extra:
        raise RuntimeError(
            'MainNet parameters are outside the known registration list: %s'
            % extra[:8])
    names, shapes = [], []
    for child in child_order:
        for name, shape in buckets[child]:
            names.append(name)
            shapes.append(shape)
    return names, shapes


def _state_slot(state, index):
    if index in state:
        return state[index]
    key = str(index)
    if key in state:
        return state[key]
    return None


def _moment_shapes(saved_state, count: int) -> List[Optional[Tuple[int, ...]]]:
    state = saved_state.get('state') or {}
    shapes = []
    for index in range(count):
        slot = _state_slot(state, index)
        if not slot or not torch.is_tensor(slot.get('exp_avg')):
            shapes.append(None)
            continue
        shapes.append(tuple(int(s) for s in slot['exp_avg'].shape))
    return shapes


def _clone_slot(slot) -> Dict:
    out = {}
    for key, value in slot.items():
        if torch.is_tensor(value):
            out[key] = value.detach().cpu().clone()
        else:
            out[key] = value
    return out


def _check_moments(slot, shape, name: str) -> None:
    for key in ('exp_avg', 'exp_avg_sq'):
        value = slot.get(key)
        if value is None:
            continue
        if tuple(value.shape) != tuple(shape):
            raise RuntimeError(
                'Adam %s for %s has shape %s, parameter shape is %s'
                % (key, name, tuple(value.shape), tuple(shape)))


def _profiles_for(variant: str):
    variant = str(variant or '')
    if variant == 'csfi_fgrg_mgain_topk_v3':
        return ((PROFILE_FGRG_774701E, FGRG_774701E_CHILDREN),)
    if variant in ('csfi_lfca_v1', 'csfi_lfca_mgain_topk_v2'):
        return (
            (PROFILE_LEGACY_B122247, LEGACY_B122247_CHILDREN),
            (PROFILE_LEGACY_774701E, LEGACY_774701E_CHILDREN),
        )
    return ()


def _match_profile(mainnet, current_names, current_shapes, moment_shapes, variant):
    """Return (profile_name, old_names) or raise if the order is not unique."""
    if not any(shape is not None for shape in moment_shapes):
        return 'empty_optimizer_state', list(current_names)
    matches = []
    for profile, children in _profiles_for(variant):
        names, shapes = _child_names(mainnet, children, trainable_only=True)
        if len(names) != len(current_names) or len(shapes) != len(moment_shapes):
            continue
        if set(names) != set(current_names):
            continue
        ok = True
        for saved, expected in zip(moment_shapes, shapes):
            if saved is not None and tuple(saved) != tuple(expected):
                ok = False
                break
        if ok:
            matches.append((profile, names))
    if len(matches) == 1:
        return matches[0][0], matches[0][1]
    if len(matches) == 0:
        raise RuntimeError(
            'Refusing to restore Adam state: this pack has no optimizer '
            'parameter manifest, and its moment shapes do not match a tested '
            'registration order for %s. Model weights can still be loaded '
            'for inference.' % variant)
    names = [item[0] for item in matches]
    raise RuntimeError(
        'Refusing to restore Adam state: moment shapes match more than one '
        'known order (%s). Model weights can still be loaded for inference.'
        % ', '.join(names))


def _saved_group_counts(saved_state) -> List[int]:
    groups = saved_state.get('param_groups') or []
    return [len(group.get('params') or []) for group in groups]


def restore_optimizer_state(model, opt, saved_state, pack) -> str:
    """Load Adam state onto ``opt`` before any ``step``.

    Returns the profile or ``manifest`` used. Raises before loading when the
    mapping is incomplete or ambiguous.
    """
    if not isinstance(saved_state, dict) or 'param_groups' not in saved_state:
        raise RuntimeError('optimizer checkpoint is missing param_groups')
    manifest = optimizer_param_manifest(model, opt)
    saved_manifest = None if not isinstance(pack, dict) else pack.get(
        'optimizer_param_manifest')
    current_names = []
    current_shapes = []
    for group in manifest['groups']:
        current_names.extend(group['names'])
        current_shapes.extend(tuple(shape) for shape in group['shapes'])
    counts = _saved_group_counts(saved_state)
    live_counts = [len(group['names']) for group in manifest['groups']]
    if counts != live_counts:
        raise RuntimeError(
            'Refusing to restore Adam state: group sizes saved %s do not match '
            'the current optimizer %s.' % (counts, live_counts))
    if saved_manifest:
        old_names = _names_from_manifest(saved_manifest, live_counts)
        how = 'manifest'
    else:
        variant = ''
        if isinstance(pack, dict):
            variant = pack.get('model_variant') or (
                pack.get('config') or {}).get('model_variant') or ''
        main = model.module.MainNet if hasattr(model, 'module') else model.MainNet
        group0 = manifest['groups'][0]['names']
        bare = [n[len('MainNet.'):] if n.startswith('MainNet.') else n
                for n in group0]
        moments = _moment_shapes(saved_state, len(group0))
        how, old_bare = _match_profile(
            main, bare,
            [tuple(s) for s in manifest['groups'][0]['shapes']],
            moments, variant)
        prefix = 'MainNet.' if group0 and group0[0].startswith('MainNet.') else ''
        old_names = [prefix + n for n in old_bare]
        for group in manifest['groups'][1:]:
            old_names.extend(group['names'])
    if len(old_names) != len(current_names) or len(set(old_names)) != len(old_names):
        raise RuntimeError(
            'Refusing to restore Adam state: parameter names are incomplete '
            'or duplicated.')
    if set(old_names) != set(current_names):
        raise RuntimeError(
            'Refusing to restore Adam state: saved and current parameter '
            'names differ.')
    _load_permuted(opt, saved_state, old_names, current_names, current_shapes)
    return how


def _names_from_manifest(saved_manifest, live_counts) -> List[str]:
    if not isinstance(saved_manifest, dict) or saved_manifest.get('version') != MANIFEST_VERSION:
        raise RuntimeError(
            'optimizer_param_manifest version %r is not supported'
            % (None if not isinstance(saved_manifest, dict)
               else saved_manifest.get('version')))
    groups = saved_manifest.get('groups')
    if not isinstance(groups, list) or [len(g.get('names') or []) for g in groups] != live_counts:
        raise RuntimeError(
            'optimizer_param_manifest group sizes do not match this optimizer')
    names = []
    for group in groups:
        names.extend(group['names'])
    return names


def _load_permuted(opt, saved_state, old_names, new_names, new_shapes) -> None:
    old_index = {name: index for index, name in enumerate(old_names)}
    state = saved_state.get('state') or {}
    new_state = {}
    for new_i, name in enumerate(new_names):
        slot = _state_slot(state, old_index[name])
        if slot is None:
            continue
        _check_moments(slot, new_shapes[new_i], name)
        new_state[new_i] = _clone_slot(slot)
    rebuilt = {
        'state': new_state,
        'param_groups': [],
    }
    cursor = 0
    for saved_group, live_group in zip(
            saved_state['param_groups'], opt.param_groups):
        width = len(live_group['params'])
        group = {k: v for k, v in saved_group.items() if k != 'params'}
        if 'role' in live_group:
            group['role'] = live_group['role']
        group['params'] = list(range(cursor, cursor + width))
        rebuilt['param_groups'].append(group)
        cursor += width
    opt.load_state_dict(rebuilt)
