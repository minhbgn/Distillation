"""Build a private EXP-025V3 ledger on the asset machine from reviewed inputs."""
import argparse
import os
from pathlib import Path
import random

from . import v3_calibration as calibration
from .v3_contract import ROOT, SUITES, digest, identity, lc, p, reference, require, sha
from evaluation.runners.run_lmms_matrix import source_check


def development_hashes():
    # Reuse the same population and media checks as the worker. No model or scoring.
    from evaluation.protocols.postquant_videos import screen
    previous = p.read(p.STATIC / 'protocol.json')
    frozen = screen(previous)
    binding = p.digest(frozen['videos'])
    require(binding == reference()[0]['device']['identities']['videos'],
            'Development population differs from EXP-025')
    source_check()  # Pin the harness before rendering prompts for the worker's ID checks.
    frozen['policy'] = previous['policy']
    _, media = calibration.development(frozen)
    require(set(media) == {(s, i) for s, n in SUITES.items() for i in range(n)},
            'Incomplete development coverage')
    return binding, set(media.values())


def image_pool(subset, root):
    """Extract only the first user turn. Ignore historical machine paths."""
    root = root.resolve(strict=True)
    require(root.is_dir() and len(subset['records']) == 32768
            and subset['recipe']['max_pixels'] == 589824
            and subset['recipe']['max_length'] == 4096, 'Unexpected training subset')
    rows = []
    for record in subset['records']:
        sample = record['sample']
        image = sample.get('image')
        turns = sample.get('conversations')
        if not isinstance(image, str) or not image or not turns or turns[0].get('from') != 'human':
            continue
        require(not Path(image).is_absolute() and '..' not in Path(image).parts,
                'Unexpected relative image path')
        prompt = turns[0]['value'].replace('<image>', '').strip()
        if prompt:
            rows.append(dict(path=str(root / image), prompt=prompt))
    return rows


def validate_pool(kind, pool):
    require(isinstance(pool, list) and len(pool) >= 64, f'Need at least 64 {kind} candidates')
    for item in pool:
        require(isinstance(item, dict) and set(item) == {'path', 'prompt'}
                and isinstance(item['path'], str) and Path(item['path']).is_absolute()
                and isinstance(item['prompt'], str) and item['prompt'].strip()
                and all(tag not in item['prompt'] for tag in ('<image>', '<video>', '<|im_start|>')),
                f'Expected absolute {kind} paths and plain user prompts only')


def select(kind, pool, blocked, rng):
    order = list(range(len(pool)))
    rng.shuffle(order)
    selected = []
    for index in order:
        item = pool[index]
        path = Path(item['path'])
        require(path.is_file(), f'Missing {kind} candidate at index {index}')
        media = sha(path)
        if media in blocked:
            continue
        blocked.add(media)
        selected.append(dict(kind=kind, media=media, **item))
        if len(selected) == 64:
            return selected
    raise ValueError(f'Too few disjoint {kind} candidates after byte-level exclusions')


def prepare(images, videos, confirmation, output, image_root=None):
    require(not output.is_symlink(), 'Refusing a symlink output directory')
    output = output.resolve()
    require(not output.is_relative_to(ROOT), 'Choose private storage outside the checkout')
    require(not output.exists(), 'Use a fresh output directory')
    inputs = dict(images=images, videos=videos, confirmation=confirmation)
    hashes = {name: sha(path) for name, path in inputs.items()}
    held = lc.read(confirmation)
    require(isinstance(held, list) and held and all(map(identity, held)),
            'Supply the complete nonempty confirmation SHA-256 list')
    pools = dict(image=lc.read(images), video=lc.read(videos))
    if image_root is not None:
        pools['image'] = image_pool(pools['image'], image_root)
    for kind, pool in pools.items():
        validate_pool(kind, pool)
    require(hashes == {name: sha(path) for name, path in inputs.items()}, 'Input changed')
    binding, dev = development_hashes()
    require(dev.isdisjoint(held), 'Confirmation media overlap development')
    blocked = dev.union(held)
    rng = random.Random(42)
    rows = select('image', pools['image'], blocked, rng) + select('video', pools['video'], blocked, rng)
    record = dict(seed=42, script=sha(Path(__file__)), inputs=hashes, development=binding,
                  excluded=digest(sorted(dev.union(held))), subset_mode=image_root is not None,
                  candidates={k: len(v) for k, v in pools.items()}, selection=digest(rows))
    output.mkdir(mode=0o700)
    write_ledger(output, record, rows, held, dev)


def write_ledger(output, record, rows, held, dev):
    require(dev.isdisjoint(held) and dev.isdisjoint(row['media'] for row in rows),
            'Development media overlap')
    source = output / 'sampling.json'
    lc.write(source, record)
    ledger = dict(seed=42, source=sha(source), rows=rows, confirmation=sorted(set(held)))
    calibration.validate(ledger)
    path = output / 'calibration.json'
    lc.write(path, ledger)
    require(lc.read(path) == ledger and lc.read(source) == record, 'Written ledger changed')
    print('Private ledger', path)
    print('Selected 64 images and 64 videos. Unique development and confirmation files',
          len(dev), len(set(held)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('images', 'videos', 'confirmation', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--image-root', type=Path, help='Use GRACE subset.json with this ShareGPT4V data root')
    args = cli.parse_args()
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    prepare(**vars(args))


if __name__ == '__main__':
    main()
