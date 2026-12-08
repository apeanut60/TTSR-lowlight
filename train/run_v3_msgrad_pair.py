#!/usr/bin/env python3
"""CLI for the v3 C0/C1 pair. Importing this file does not train.

Commands:
  preflight   verify the source pack and write protocol files
  execute     derive both arms and train C0 then C1 for 20 epochs
  resume-c0   continue C0 from its own last checkpoint
  resume-c1   continue C1 from its own last checkpoint
  summarize   write summary.json from the logs already on disk
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from block_amend_v3 import (  # noqa: E402
    REAL_SOURCE, REAL_SPLIT, continue_pair, execute_pair, preflight,
    resume_arm, summarize, ARM_C0, ARM_C1,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description='v3 msgrad C0/C1 pair')
    parser.add_argument(
        'command',
        choices=('preflight', 'execute', 'continue', 'resume-c0', 'resume-c1', 'summarize'))
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--source', default=REAL_SOURCE)
    parser.add_argument('--split-dir', default=REAL_SPLIT)
    parser.add_argument('--dataset', default='lolv2_real')
    parser.add_argument('--smoke', action='store_true',
                        help='preflight only: one real forward/backward if the GPU is free')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument(
        '--optimizer-order-profile', default='',
        help='Historical Adam order for a source pack with no manifest. '
             'Not selected automatically.')
    parser.add_argument(
        '--optimizer-order-evidence', default='',
        help='Human declaration of why that profile matches the pack.')
    parser.add_argument(
        '--allow-other-dataset', action='store_true',
        help='Keep the same entry for a later Huawei/Nikon pack. '
             'Requires an explicit --source and --split-dir. Does not run by default.')
    args = parser.parse_args(argv)
    profile = str(args.optimizer_order_profile or '')
    evidence = str(args.optimizer_order_evidence or '')
    if bool(profile) != bool(evidence.strip()):
        raise SystemExit(
            'optimizer-order-profile and optimizer-order-evidence must be set together')
    if profile:
        from block_amend_optim import KNOWN_OPTIMIZER_PROFILES
        if profile not in KNOWN_OPTIMIZER_PROFILES:
            raise SystemExit(
                'unknown optimizer_order_profile %r' % profile)
    if args.dataset != 'lolv2_real':
        if not args.allow_other_dataset:
            raise SystemExit(
                'This round prepares Real only. Huawei/Nikon are not started. '
                'A later run can pass --dataset and --allow-other-dataset with '
                'that dataset\'s own --source and --split-dir.')
        if os.path.abspath(args.source) == os.path.abspath(REAL_SOURCE) or \
                os.path.abspath(args.split_dir) == os.path.abspath(REAL_SPLIT):
            raise SystemExit(
                'Refusing to load the Real checkpoint or Real split for %s.'
                % args.dataset)
    if args.command == 'preflight':
        report = preflight(
            args.run_dir, args.source, args.split_dir,
            smoke=args.smoke, cpu=args.cpu)
        print('preflight ok training_started=%s smoke=%s' % (
            report['training_started'], report['smoke']))
        return
    if args.command == 'continue':
        summary = continue_pair(
            args.run_dir, cpu=args.cpu,
            order_profile=profile, order_evidence=evidence)
        print(summary['primary'])
        return
    if args.command == 'execute':
        if args.num_workers < 0:
            raise SystemExit('num-workers must be >= 0')
        summary = execute_pair(
            args.run_dir, args.source, args.split_dir,
            num_workers=args.num_workers, cpu=args.cpu,
            order_profile=profile, order_evidence=evidence)
        print(summary['primary'])
        return
    if args.command == 'resume-c0':
        print(resume_arm(
            args.run_dir, ARM_C0, cpu=args.cpu,
            order_profile=profile, order_evidence=evidence))
        return
    if args.command == 'resume-c1':
        print(resume_arm(
            args.run_dir, ARM_C1, cpu=args.cpu,
            order_profile=profile, order_evidence=evidence))
        return
    if args.command == 'summarize':
        print(summarize(args.run_dir)['primary'])
        return
    raise SystemExit('unknown command')


if __name__ == '__main__':
    main()
