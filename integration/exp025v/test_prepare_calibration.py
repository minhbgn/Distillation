"""Synthetic CPU checks. Never open real media or run the scorer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from . import prepare_calibration as prep


class Ledger(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def pool(self, name):
        rows = []
        for i in range(66):
            path = self.root / f'{name}-{i}'
            path.write_text(f'{name} {i}')
            rows.append(dict(path=str(path), prompt='Describe the scene.'))
        return rows

    def write(self, name, data):
        path = self.root / name
        prep.lc.write(path, data)
        return path

    def test_sampling_and_replay(self):
        images, videos = self.pool('images'), self.pool('videos')
        images[-1] = images[0]
        videos[-1] = images[1]
        held = prep.sha(images[0]['path'])
        dev = prep.sha(videos[0]['path'])
        inputs = (self.write('images', images), self.write('videos', videos), self.write('held', [held]))
        with mock.patch.object(prep, 'development_hashes', return_value=(prep.digest('frame'), {dev})):
            for name in ('one', 'two'):
                prep.prepare(*inputs, self.root / name)
            with self.assertRaisesRegex(ValueError, 'fresh'):
                prep.prepare(*inputs, self.root / 'one')
        first = self.root / 'one'
        ledger = prep.lc.read(first / 'calibration.json')
        self.assertEqual(ledger, prep.lc.read(self.root / 'two/calibration.json'))
        self.assertEqual(ledger['source'], prep.sha(first / 'sampling.json'))
        self.assertEqual(prep.digest(ledger['rows']), prep.lc.read(first / 'sampling.json')['selection'])
        self.assertTrue(prep.calibration.validate(ledger).isdisjoint([dev, held]))
        self.assertEqual(first.stat().st_mode & 0o077, 0)

    def test_overlap_and_shortage(self):
        candidates = self.write('pool', self.pool('a'))
        held = prep.digest('holdout')
        inputs = (candidates, candidates, self.write('held', [held]), self.root / 'new')
        with mock.patch.object(prep, 'development_hashes', return_value=('frame', {held})):
            with self.assertRaisesRegex(ValueError, 'overlap'):
                prep.prepare(*inputs)
        with mock.patch.object(prep, 'development_hashes', return_value=('frame', {prep.digest('other')})):
            with self.assertRaisesRegex(ValueError, 'Too few disjoint'):
                prep.prepare(*inputs)
        self.assertFalse(inputs[-1].exists())

    def test_no_answers(self):
        rows = self.pool('a')
        rows[0]['answer'] = 'no'
        with self.assertRaisesRegex(ValueError, 'plain user'):
            prep.validate_pool('image', rows)
        sample = dict(image='a.png', conversations=[{'from':'human', 'value':'<image>\nPrompt'},
                                                    {'from':'gpt', 'value':'Never include this'}])
        subset = dict(recipe=dict(max_pixels=589824, max_length=4096), records=[dict(sample=sample)]*32768)
        self.assertEqual(prep.image_pool(subset, self.root)[0], dict(path=str(self.root/'a.png'), prompt='Prompt'))

    def test_reject_invalid_exclusions_before_media_reads(self):
        pool = self.write('pool', self.pool('a'))
        with mock.patch.object(prep, 'development_hashes') as development:
            for i, bad in enumerate(([], ['bad'], {prep.digest('private'): True})):
                with self.assertRaisesRegex(ValueError, 'confirmation'):
                    prep.prepare(pool, pool, self.write(str(i), bad), self.root / 'new')
            development.assert_not_called()

    @mock.patch.object(prep, 'source_check')
    def test_frozen_identity(self, check):
        fake = {(s, i): prep.digest([s, i]) for s, n in prep.SUITES.items() for i in range(n)}
        with mock.patch.object(prep.calibration, 'development', return_value=({}, fake)):
            binding, media = prep.development_hashes()
            check.assert_called_once()
            self.assertEqual(len(media), 850)
            self.assertEqual(binding, '62b5783eace4a23a9321cf9c708deb738bc3ff9fc13a04a01bd2740e1df77e6a')
            fake.popitem()
            with self.assertRaisesRegex(ValueError, 'Incomplete development'):
                prep.development_hashes()
