"""Server-side CPU preparation for EXP-025V3. No downloads, GPU dispatch or scoring."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import shutil
from zipfile import ZipFile

from . import prepare_calibration as prep
from .v3_contract import (GRACE, HERE, ROOT, digest, lc, require, sha, validate_review)

REVISION = '2432e9724f88ed9f40010e2989f104570a91de4e'
SUBSET = GRACE / 'experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/subset.json'
SUBSET_HASH = 'c69d8351b7f43842e9d777e23c9864ffeee0c404b4244fd373c71b2474feb099'
ABC = HERE / 'reports/v3_abc_20261227T161140_111392Z'
FILES = ('train.csv', 'val.csv', 'map_vid_vidorID.json', 'NExTVideo.zip')
COUNTS = {'train': (3870, 34132), 'val': (570, 4996)}


def scripts():
    return {name: sha(HERE / name) for name in
            ('nextqa.py', 'prepare_calibration.py', 'q2.sh', 'q2_runtime.py')}


def split(path, name):
    # Keep one question per training video. Validation contributes IDs only.
    videos = {}
    count = 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        csv_rows = csv.DictReader(stream)
        fields = csv_rows.fieldnames or []
        require(len(set(fields)) == len(fields) and {'video', 'question', 'qid'} <= set(fields),
                'Unexpected NExT-QA CSV header')
        for row in csv_rows:
            count += 1
            key = row['video']
            require(None not in row and key and key.isascii() and key.isdigit(), 'Invalid video ID')
            if name == 'val':
                videos[key] = None
                continue
            question = (row['question'] or '').strip()
            require(row['qid'] and question, 'Missing training question or question ID')
            rank = digest([42, key, row['qid'], question])
            if key not in videos or rank < videos[key][0]:
                videos[key] = rank, question
    require((len(videos), count) == COUNTS[name],
            f'{name} split drift: found {len(videos)} videos and {count} questions')
    return videos


def stem(value):
    path = PurePosixPath(str(value).replace('\\', '/'))
    return path.with_suffix('') if path.suffix.lower() == '.mp4' else path


def index(archive, mapping, ids):
    # VidOR identifiers may include the enclosing folder. Require an unambiguous match.
    members = {}
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if path.suffix.lower() != '.mp4' or '__MACOSX' in path.parts or path.name.startswith('._'):
            continue
        require(not path.is_absolute() and '..' not in path.parts and entry.file_size > 0
                and not entry.flag_bits & 1, 'Invalid video entry')
        members.setdefault(path.stem, []).append(entry)
    result = {}
    for key in sorted(ids):
        require(key in mapping and isinstance(mapping[key], (str, int)), 'Missing VidOR mapping')
        target = stem(mapping[key])
        require(target.name and not target.is_absolute() and '..' not in target.parts,
                'Invalid VidOR mapping')
        candidates = [entry for entry in members.get(target.name, [])
                      if stem(entry.filename).parts[-len(target.parts):] == target.parts]
        if not candidates:
            candidates = members.get(target.name, [])
        if not candidates:
            candidates = members.get(key, [])
        require(len(candidates) == 1, f'Expected one MP4 per video, found {len(candidates)}')
        result[key] = candidates[0]
    require(len({v.filename for v in result.values()}) == len(ids), 'Reused train/validation MP4')
    return result


def media_hash(archive, entry):
    with archive.open(entry) as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(source, image_root, output):
    require(not output.is_symlink(), 'Unexpected output symlink')
    source, output = source.resolve(strict=True), output.resolve()
    require(not source.is_relative_to(ROOT) and not output.is_relative_to(ROOT)
            and not output.exists(), 'Use private inputs and a fresh output outside Git')
    require(sha(SUBSET) == SUBSET_HASH, 'GRACE subset drift')
    images = prep.image_pool(lc.read(SUBSET), image_root)
    prep.validate_pool('image', images)
    paths = {name: source / name for name in FILES}
    require(all(path.is_file() and not path.is_symlink() for path in paths.values()),
            'Missing private NExT-QA inputs or unexpected symlink')
    hashes = {name: sha(paths[name]) for name in FILES[:-1]}
    train = split(paths['train.csv'], 'train')
    val = split(paths['val.csv'], 'val')
    require(train.keys().isdisjoint(val), 'Overlapping split IDs')
    mapping = lc.read(paths['map_vid_vidorID.json'])
    print('Checking archive and input identities', flush=True)
    require(all(sha(paths[name]) == value for name, value in hashes.items()), 'Changed annotations')
    hashes['NExTVideo.zip'] = sha(paths['NExTVideo.zip'])
    with ZipFile(paths['NExTVideo.zip']) as archive:
        members = index(archive, mapping, train.keys() | val.keys())
        held = {key: media_hash(archive, members[key]) for key in sorted(val)}
        require(len(set(held.values())) == len(val), 'Duplicate validation media. Review source bytes')
        print('Checking frozen development exclusions', flush=True)
        binding, dev = prep.development_hashes()
        require(dev.isdisjoint(held.values()), 'Validation overlaps development')
        blocked = dev.union(held.values())
        rng = random.Random(42)
        rows = prep.select('image', images, blocked, rng)
        order = sorted(train)
        rng.shuffle(order)
        selected = {}
        output.mkdir(mode=0o700)
        clips = output / 'clips'
        clips.mkdir(mode=0o700)
        for key in order:
            entry = members[key]
            checksum = media_hash(archive, entry)
            if checksum in blocked:
                continue
            blocked.add(checksum)
            dest = clips / f'{len(selected):03}.mp4'
            with archive.open(entry) as src, dest.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            require(sha(dest) == checksum, 'Changed video during extraction')
            selected[key] = dict(member=entry.filename, media=checksum, question=train[key][0])
            rows.append(dict(kind='video', path=str(dest), media=checksum, prompt=train[key][1]))
            if len(selected) == 64:
                break
    require(len(selected) == 64, 'Insufficient disjoint train clips')
    prep.validate_pool('video', [{k: row[k] for k in ('path', 'prompt')} for row in rows[64:]])
    lc.write(output / 'confirmation.json', sorted(held.values()))
    lc.write(output / 'inventory.json', dict(validation=held, selected=selected))
    record = dict(seed=42, revision=REVISION, inputs=dict(hashes, subset=SUBSET_HASH),
                  scripts=scripts(),
                  development=binding, excluded=digest(sorted(dev.union(held.values()))),
                  candidates=dict(image=len(images), video=len(train)), selection=digest(rows),
                  inventory=sha(output / 'inventory.json'), confirmation=sha(output / 'confirmation.json'))
    prep.write_ledger(output, record, rows, list(held.values()), dev)


def read_sample(folder):
    folder = folder.resolve(strict=True)
    require(not folder.is_relative_to(ROOT), 'Keep the review outside Git')
    cal = folder / 'calibration.json'
    data = lc.read(cal)
    prep.calibration.validate(data)
    record = lc.read(folder / 'sampling.json')
    inventory = lc.read(folder / 'inventory.json')
    held = inventory['validation']
    chosen = inventory['selected']
    require(data['source'] == sha(folder / 'sampling.json') and record['revision'] == REVISION
            and record['scripts'] == scripts()
            and record['selection'] == digest(data['rows']) and record['inputs']['subset'] == SUBSET_HASH
            and record['inventory'] == sha(folder / 'inventory.json')
            and record['confirmation'] == sha(folder / 'confirmation.json')
            and len(held) == len(set(held.values())) == COUNTS['val'][0]
            and sorted(held.values()) == data['confirmation'] == lc.read(folder / 'confirmation.json')
            and set(held).isdisjoint(chosen) and len(chosen) == 64
            and {v['media'] for v in chosen.values()} == {r['media'] for r in data['rows'][64:]},
            'Sampling or exclusion inventory drift')
    require(all(sha(Path(row['path'])) == row['media'] for row in data['rows']),
            'Selected media changed')
    return data


def check(folder):
    from PIL import Image
    import decord
    data = read_sample(folder)
    durations = []
    for row in data['rows']:
        if row['kind'] == 'image':
            with Image.open(row['path']) as image:
                image.convert('RGB').load()
        else:
            video = decord.VideoReader(row['path'], ctx=decord.cpu(0), num_threads=1)
            fps = float(video.get_avg_fps())
            require(len(video) > 0 and math.isfinite(fps) and fps > 0, 'Invalid video metadata')
            video[0]
            video[len(video)-1]
            durations.append(len(video)/fps)
            del video
    print('Verified 64 images and 64 clips. Duration seconds',
          dict(total=round(sum(durations), 1), shortest=round(min(durations), 1),
               longest=round(max(durations), 1), frames_at_2fps=sum(math.ceil(x*2) for x in durations)))


def review(folder, export_python, pooled_pp=None, priority_pp=None, *, quality='off'):
    read_sample(folder)
    cal = folder / 'calibration.json'
    require(export_python.is_file() and os.access(export_python, os.X_OK), 'Invalid export Python')
    if priority_pp is None:
        priority_pp = {}
    policy = dict(abc=sha(ABC / 'manifest.json'), calibration=sha(cal), export_python=sha(export_python),
                  quality=quality, pooled_pp=pooled_pp, priority_pp=priority_pp)
    require(isinstance(priority_pp, dict), 'Expected a suite-to-limit object')
    validate_review(policy)
    path = folder / f'review-{quality}.json'
    lc.write(path, policy)
    print('Review', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    make = commands.add_parser('build')
    for key in ('source', 'image-root', 'output'):
        make.add_argument('--' + key, required=True, type=Path)
    commands.add_parser('check').add_argument('--folder', required=True, type=Path)
    policy = commands.add_parser('review')
    policy.add_argument('--folder', required=True, type=Path)
    policy.add_argument('--export-python', required=True, type=Path)
    policy.add_argument('--quality', choices=['off', 'development'], default='off')
    policy.add_argument('--pooled-pp', type=float)
    policy.add_argument('--priority-pp', type=json.loads)
    args = vars(parser.parse_args())
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    action = args.pop('action')
    {'build': build, 'check': check, 'review': review}[action](**args)


if __name__ == '__main__':
    main()
