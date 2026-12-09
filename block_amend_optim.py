"""Optimizer identity for block-amend checkpoints.

New packs carry ``optimizer_param_manifest``. That manifest is the parameter
identity. A pack without one does not get an order picked from moment shapes:
a same-shape swap can still look unique. Restoring that Adam state requires
an explicit ``optimizer_order_profile`` plus evidence, and the profile is only
a human declaration of the historical constructor.

State is read by the ids stored in ``param_groups[*]['params']``, not by
assuming those ids are ``0 .. N-1``.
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

KNOWN_OPTIMIZER_PROFILES = (
    PROFILE_LEGACY_B122247,
    PROFILE_LEGACY_774701E,
    PROFILE_FGRG_774701E,
)

_PROFILE_CHILDREN = {
    PROFILE_LEGACY_B122247: LEGACY_B122247_CHILDREN,
    PROFILE_LEGACY_774701E: LEGACY_774701E_CHILDREN,
    PROFILE_FGRG_774701E: FGRG_774701E_CHILDREN,
}

PROFILE_BOUNDARY = (
    'An explicit optimizer_order_profile is a human declaration of historical '
    'source. It is not a proof that the running source matched that profile.'
)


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


def _clone_slot(slot) -> Dict:
    out = {}
    for key, value in slot.items():
        if torch.is_tensor(value):
            # ``step`` keeps the device it was saved with. Moment tensors are
            # detached copies; ``load_state_dict`` moves those onto the
            # parameter and leaves ``step`` where it is.
            if key == 'step':
                out[key] = value.detach().clone()
            else:
                out[key] = value.detach().cpu().clone()
        else:
            out[key] = value
    return out


def _require_adam_slot(slot, shape, name: str) -> None:
    if not isinstance(slot, dict) or len(slot) == 0:
        raise RuntimeError(
            'Adam state for %s is present but empty. A missing slot means the '
            'parameter was uninitialized; a present slot must be intact.'
            % name)
    for key in ('exp_avg', 'exp_avg_sq'):
        value = slot.get(key)
        if not torch.is_tensor(value):
            raise RuntimeError(
                'Adam state for %s is missing %s. This slot is damaged, not '
                'an uninitialized parameter.' % (name, key))
        if tuple(int(s) for s in value.shape) != tuple(shape):
            raise RuntimeError(
                'Adam %s for %s has shape %s, parameter shape is %s'
                % (key, name, tuple(value.shape), tuple(shape)))
    if 'max_exp_avg_sq' in slot:
        value = slot.get('max_exp_avg_sq')
        if not torch.is_tensor(value) or tuple(int(s) for s in value.shape) != tuple(shape):
            raise RuntimeError(
                'Adam max_exp_avg_sq for %s does not match parameter shape %s'
                % (name, tuple(shape)))
    if 'step' not in slot:
        raise RuntimeError('Adam state for %s is missing step' % name)
    step = slot['step']
    if torch.is_tensor(step):
        if int(step.ndim) != 0:
            raise RuntimeError('Adam step for %s is not a scalar' % name)
    elif isinstance(step, bool) or not isinstance(step, (int, float)):
        raise RuntimeError('Adam step for %s is not a scalar' % name)


def _canon_id(value, label: str):
    """One identity for an int and its canonical decimal string.

    ``1`` and ``"1"`` are the same id. A second slot under the other spelling
    is a conflict, not a second parameter. ``"01"`` is not a canonical int.
    """
    if isinstance(value, bool):
        raise RuntimeError('illegal optimizer state id %r (%s)' % (value, label))
    if isinstance(value, int):
        return ('int', int(value))
    if isinstance(value, str) and value.isdigit() and str(int(value)) == value:
        return ('int', int(value))
    if isinstance(value, str) and value:
        return ('str', value)
    raise RuntimeError('illegal optimizer state id %r (%s)' % (value, label))


def _index_saved_state(saved_state):
    """Return ``(state_by_id, ids_in_param_order)``.

    Every non-empty state slot must belong to a saved parameter. Ids may be
    sparse, large, or non-monotonic. Duplicate ids are refused.
    """
    raw = saved_state.get('state', None)
    if not isinstance(raw, dict):
        raise RuntimeError(
            'optimizer checkpoint is missing state. An absent state dict is '
            'not an empty optimizer.')
    state = {}
    spellings = {}
    for key, slot in raw.items():
        cid = _canon_id(key, 'state')
        if cid in state:
            raise RuntimeError(
                'optimizer state ids %r and %r are one identity with two slots'
                % (spellings[cid], key))
        state[cid] = slot
        spellings[cid] = key
    ordered = []
    owners = {}
    groups = saved_state.get('param_groups') or []
    for group_index, group in enumerate(groups):
        params = group.get('params')
        if not isinstance(params, list):
            raise RuntimeError(
                'optimizer param_groups[%d] has no params list' % group_index)
        for position, raw_id in enumerate(params):
            cid = _canon_id(raw_id, 'param_groups')
            if cid in owners:
                prev = owners[cid]
                raise RuntimeError(
                    'optimizer state id %s is used by group %s position %s '
                    'and group %s position %s'
                    % (cid[1], prev[0], prev[1], group_index, position))
            owners[cid] = (group_index, position)
            ordered.append(cid)
    for cid in state:
        if cid not in owners:
            raise RuntimeError(
                'Adam state id %s does not belong to any saved parameter. '
                'A missed lookup is not an uninitialized optimizer.'
                % (cid[1],))
    return state, ordered


def _profiles_for(variant: str):
    variant = str(variant or '')
    if variant == 'csfi_fgrg_mgain_topk_v3':
        return (PROFILE_FGRG_774701E,)
    if variant == 'csfi_fgrg_mgain_topk_v3_latecond':
        # The new affine tensors sit inside fgrg31/32/33. The historical
        # FGRG profile does not name them. Same-run resume uses the manifest.
        return ()
    if variant in ('csfi_lfca_v1', 'csfi_lfca_mgain_topk_v2'):
        return (PROFILE_LEGACY_B122247, PROFILE_LEGACY_774701E)
    return ()


def _variant_of(pack) -> str:
    if not isinstance(pack, dict):
        return ''
    variant = pack.get('model_variant') or ''
    if not variant and isinstance(pack.get('config'), dict):
        variant = pack['config'].get('model_variant') or ''
    return str(variant or '')


def _main_module(model):
    if hasattr(model, 'module') and hasattr(model.module, 'MainNet'):
        return model.module.MainNet
    if not hasattr(model, 'MainNet'):
        raise RuntimeError(
            'optimizer profile restore needs model.MainNet; this model has none')
    return model.MainNet


def _check_group_structure(saved_state, live) -> None:
    saved_groups = saved_state.get('param_groups') or []
    live_groups = live['groups']
    if len(saved_groups) != len(live_groups):
        raise RuntimeError(
            'Refusing to restore Adam state: saved group count %d does not '
            'match the current optimizer %d.'
            % (len(saved_groups), len(live_groups)))
    for index, (saved, group) in enumerate(zip(saved_groups, live_groups)):
        width = len(saved.get('params') or [])
        if width != len(group['names']):
            raise RuntimeError(
                'Refusing to restore Adam state: group %d (%s) saved %d '
                'parameters and the current optimizer has %d.'
                % (index, group['role'], width, len(group['names'])))
        if 'role' in saved and saved['role'] != group['role']:
            raise RuntimeError(
                'Refusing to restore Adam state: saved group %d role %r does '
                'not match current role %r. Group hyperparameters are not '
                'moved across roles.'
                % (index, saved.get('role'), group['role']))


def _live_shapes(live) -> Dict[str, Tuple[int, ...]]:
    shapes = {}
    for group in live['groups']:
        for name, shape in zip(group['names'], group['shapes']):
            shapes[name] = tuple(int(s) for s in shape)
    return shapes


def _prefix_for(group_names: Sequence[str]) -> str:
    if group_names and str(group_names[0]).startswith('MainNet.'):
        return 'MainNet.'
    return ''


def _names_from_profile(model, live, profile: str, variant: str):
    allowed = _profiles_for(variant)
    if profile not in _PROFILE_CHILDREN:
        raise RuntimeError(
            'unknown optimizer_order_profile %r. Known profiles: %s.'
            % (profile, ', '.join(KNOWN_OPTIMIZER_PROFILES)))
    if profile not in allowed:
        known = ', '.join(allowed) if allowed else '(none)'
        raise RuntimeError(
            'optimizer_order_profile %r is not a tested order for '
            'model_variant %r. Profiles for this variant: %s.'
            % (profile, variant, known))
    bare, bare_shapes = _child_names(
        _main_module(model), _PROFILE_CHILDREN[profile], trainable_only=True)
    group0 = live['groups'][0]
    if group0['role'] != 'MainNet':
        raise RuntimeError(
            'optimizer profile %s applies to the MainNet group; current '
            'group 0 is %s' % (profile, group0['role']))
    prefix = _prefix_for(group0['names'])
    names = [prefix + name for name in bare]
    shapes = [tuple(shape) for shape in bare_shapes]
    if len(names) != len(group0['names']) or set(names) != set(group0['names']):
        raise RuntimeError(
            'optimizer_order_profile %s does not name the current MainNet '
            'group (freeze, variant, or registration does not match).'
            % profile)
    live_shapes = dict(zip(group0['names'], (
        tuple(int(s) for s in shape) for shape in group0['shapes'])))
    for name, shape in zip(names, shapes):
        if live_shapes[name] != tuple(shape):
            raise RuntimeError(
                'optimizer_order_profile %s shape for %s is %s, current '
                'parameter is %s' % (profile, name, shape, live_shapes[name]))
    ordered = list(names)
    for group in live['groups'][1:]:
        ordered.extend(group['names'])
    return ordered


def _names_from_manifest(saved_manifest, live, saved_state) -> List[str]:
    if not isinstance(saved_manifest, dict):
        raise RuntimeError(
            'optimizer_param_manifest is present but damaged (not an object). '
            'Refusing to ignore it and guess an order.')
    version = saved_manifest.get('version')
    if version != MANIFEST_VERSION:
        raise RuntimeError(
            'optimizer_param_manifest version %r is not supported. Refusing '
            'to ignore it and guess an order.' % (version,))
    groups = saved_manifest.get('groups')
    saved_groups = saved_state.get('param_groups') or []
    if not isinstance(groups, list) or len(groups) != len(live['groups']):
        raise RuntimeError(
            'optimizer_param_manifest group count does not match this '
            'optimizer. Refusing to ignore it and guess an order.')
    if len(saved_groups) != len(groups):
        raise RuntimeError(
            'optimizer_param_manifest group count does not match the saved '
            'param_groups. Refusing to ignore it and guess an order.')
    ordered = []
    seen = set()
    for index, (spec, live_group, saved_group) in enumerate(
            zip(groups, live['groups'], saved_groups)):
        if not isinstance(spec, dict):
            raise RuntimeError(
                'optimizer_param_manifest group %d is damaged' % index)
        role = spec.get('role')
        names = spec.get('names')
        shapes = spec.get('shapes')
        params = saved_group.get('params') or []
        if role != live_group['role']:
            raise RuntimeError(
                'optimizer_param_manifest group %d role %r does not match '
                'current role %r. Different role groups are not reordered.'
                % (index, role, live_group['role']))
        if not isinstance(names, list) or not isinstance(shapes, list):
            raise RuntimeError(
                'optimizer_param_manifest group %d is missing names or shapes'
                % index)
        if len(names) != len(shapes) or len(names) != len(params) or len(names) != len(live_group['names']):
            raise RuntimeError(
                'optimizer_param_manifest group %d lengths names=%d shapes=%d '
                'saved_params=%d live=%d'
                % (index, len(names), len(shapes), len(params),
                   len(live_group['names'])))
        live_shapes = dict(zip(live_group['names'], live_group['shapes']))
        for name in names:
            if name in seen:
                raise RuntimeError(
                    'optimizer_param_manifest repeats parameter %s' % name)
            seen.add(name)
        if set(names) != set(live_group['names']):
            raise RuntimeError(
                'optimizer_param_manifest group %d (%s) members do not match '
                'the current group. Parameters are not moved across roles.'
                % (index, role))
        for name, shape in zip(names, shapes):
            if [int(s) for s in shape] != [int(s) for s in live_shapes[name]]:
                raise RuntimeError(
                    'optimizer_param_manifest shape for %s is %s, current '
                    'parameter is %s' % (name, list(shape), list(live_shapes[name])))
        ordered.extend(names)
    if len(seen) != len(ordered):
        raise RuntimeError('optimizer_param_manifest has duplicate names')
    return ordered


def _install_state(opt, saved_state, saved_names, state, ordered_ids, live):
    if len(saved_names) != len(ordered_ids):
        raise RuntimeError(
            'saved parameter names (%d) and state ids (%d) do not line up'
            % (len(saved_names), len(ordered_ids)))
    name_to_id = {}
    for name, cid in zip(saved_names, ordered_ids):
        if name in name_to_id:
            raise RuntimeError('saved parameter %s is listed twice' % name)
        name_to_id[name] = cid
    current = []
    for group in live['groups']:
        current.extend(group['names'])
    if set(current) != set(saved_names):
        raise RuntimeError(
            'Refusing to restore Adam state: saved and current parameter '
            'names differ.')
    shapes = _live_shapes(live)
    new_state = {}
    nonempty = 0
    for new_index, name in enumerate(current):
        cid = name_to_id[name]
        if cid not in state:
            continue
        slot = state[cid]
        _require_adam_slot(slot, shapes[name], name)
        new_state[new_index] = _clone_slot(slot)
        nonempty += 1
    if len(state) != nonempty:
        raise RuntimeError(
            'Adam restore dropped saved state (%d slots, %d installed)'
            % (len(state), nonempty))
    rebuilt_groups = []
    cursor = 0
    for saved_group, live_group in zip(saved_state['param_groups'], live['groups']):
        width = len(live_group['names'])
        group = {key: value for key, value in saved_group.items() if key != 'params'}
        group['role'] = live_group['role']
        group['params'] = list(range(cursor, cursor + width))
        rebuilt_groups.append(group)
        cursor += width
    reordered = False
    offset = 0
    for group in live['groups']:
        width = len(group['names'])
        if saved_names[offset:offset + width] != group['names']:
            reordered = True
        offset += width
    opt.load_state_dict({'state': new_state, 'param_groups': rebuilt_groups})
    return reordered, nonempty


def _basis(method: str, profile: str, evidence: str, version, reordered: bool) -> Dict:
    return {
        'method': method,
        'profile': profile or '',
        'evidence': evidence or '',
        'manifest_version': version,
        'reordered': bool(reordered),
        'boundary': PROFILE_BOUNDARY,
    }


def _dirty_blocks(pack, evidence: str) -> None:
    git = pack.get('git') if isinstance(pack, dict) else None
    if isinstance(git, dict) and git.get('dirty') is True:
        if 'dirty' not in str(evidence or '').lower():
            raise RuntimeError(
                'This checkpoint records a dirty tree. A commit id is not '
                'enough to identify the source. optimizer_order_evidence '
                'must acknowledge that the tree was dirty.')


def restore_optimizer_state(
        model, opt, saved_state, pack, *,
        order_profile: str = '', order_evidence: str = '') -> Dict:
    """Load Adam state onto ``opt`` before any further ``step``.

    Returns a record of how identity was established. On failure ``opt`` is
    left unchanged: validation finishes before ``load_state_dict``.
    """
    if not isinstance(saved_state, dict) or 'param_groups' not in saved_state:
        raise RuntimeError('optimizer checkpoint is missing param_groups')
    profile = str(order_profile or '').strip()
    evidence = str(order_evidence or '')
    if profile and profile not in KNOWN_OPTIMIZER_PROFILES:
        raise RuntimeError(
            'unknown optimizer_order_profile %r. Known profiles: %s.'
            % (profile, ', '.join(KNOWN_OPTIMIZER_PROFILES)))
    live = optimizer_param_manifest(model, opt)
    _check_group_structure(saved_state, live)
    state, ordered_ids = _index_saved_state(saved_state)
    manifest_present = isinstance(pack, dict) and 'optimizer_param_manifest' in pack
    if manifest_present:
        if profile:
            raise RuntimeError(
                'optimizer_order_profile cannot override an '
                'optimizer_param_manifest')
        saved_names = _names_from_manifest(
            pack.get('optimizer_param_manifest'), live, saved_state)
        reordered, _count = _install_state(
            opt, saved_state, saved_names, state, ordered_ids, live)
        version = pack['optimizer_param_manifest'].get('version')
        return _basis('manifest', '', '', version, reordered)
    if len(state) == 0:
        if profile:
            if not evidence.strip():
                raise RuntimeError(
                    '--optimizer_order_evidence is required with '
                    '--optimizer_order_profile. The profile is a human '
                    'declaration of source, not a proof.')
            _dirty_blocks(pack, evidence)
            saved_names = _names_from_profile(
                model, live, profile, _variant_of(pack))
            reordered, _count = _install_state(
                opt, saved_state, saved_names, state, ordered_ids, live)
            basis = _basis('empty_state', profile, evidence.strip(), None, reordered)
            return basis
        saved_names = []
        for group in live['groups']:
            saved_names.extend(group['names'])
        reordered, _count = _install_state(
            opt, saved_state, saved_names, state, ordered_ids, live)
        return _basis('empty_state', '', '', None, reordered)
    if not profile:
        raise RuntimeError(
            'Refusing to restore a non-empty Adam state without parameter '
            'identity. This pack has no optimizer_param_manifest. Shape '
            'sequences are not used to choose a source. Known explicit '
            'profiles: %s. Pass --optimizer_order_profile and '
            '--optimizer_order_evidence only as a human declaration after '
            'checking the frozen source. Model weights can still be '
            'strict-loaded for inference. Moments will not be cleared and '
            'this will not be turned into a warm-start.'
            % ', '.join(KNOWN_OPTIMIZER_PROFILES))
    if not evidence.strip():
        raise RuntimeError(
            '--optimizer_order_evidence is required with '
            '--optimizer_order_profile. The profile is a human declaration '
            'of source, not a proof.')
    _dirty_blocks(pack, evidence)
    saved_names = _names_from_profile(model, live, profile, _variant_of(pack))
    # Moment shapes confirm the declared order. They do not select it.
    shapes = _live_shapes(live)
    for name, cid in zip(saved_names, ordered_ids):
        if cid not in state:
            continue
        _require_adam_slot(state[cid], shapes[name], name)
    reordered, _count = _install_state(
        opt, saved_state, saved_names, state, ordered_ids, live)
    return _basis('explicit_profile', profile, evidence.strip(), None, reordered)
