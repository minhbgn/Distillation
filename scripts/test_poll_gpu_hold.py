"""CPU-only checks; no GPU allocation or reservation is started."""
from contextlib import nullcontext
import signal
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import poll_gpu_hold as hold


class HoldTests(unittest.TestCase):
    def run_main(self, argv):
        with patch.object(hold.signal, 'signal'), patch.object(hold, 'log'):
            return hold.main(argv)

    def test_polls_until_free_and_exits_after_one_hold(self):
        with patch.dict('sys.modules', torch=SimpleNamespace(version=SimpleNamespace(cuda='12'))), \
                patch.object(hold, 'scan', side_effect=[[], [2]]) as scan, \
                patch.object(hold, 'reserve', return_value=0) as reserve, \
                patch.object(hold.time, 'sleep') as sleep:
            self.assertEqual(self.run_main([]), 0)
        self.assertEqual(scan.call_count, 2)
        self.assertEqual(reserve.call_count, 1)
        self.assertEqual(reserve.call_args.args[1], [2])
        sleep.assert_called_once_with(10)

    def test_dry_run_never_allocates_or_sleeps(self):
        with patch.object(hold, 'scan', return_value=[0, 2]), \
                patch.object(hold, 'reserve') as reserve, \
                patch.object(hold.time, 'sleep') as sleep:
            self.assertEqual(self.run_main(['--dry-run']), 0)
        reserve.assert_not_called()
        sleep.assert_not_called()

    def test_worker_rechecks_before_importing_torch(self):
        with patch.object(hold, 'scan', return_value=[]), patch.object(hold, 'log'):
            self.assertEqual(hold.worker(hold.parser().parse_args(['--gpus', '2'])), 75)

    def test_worker_allocates_budget_and_holds_until_deadline(self):
        cuda = SimpleNamespace(device_count=lambda: 1, device=lambda _: nullcontext(),
                               mem_get_info=lambda: (1024 * hold.MIB, 1024 * hold.MIB),
                               synchronize=Mock(), OutOfMemoryError=type('OOM', (RuntimeError,), {}))
        torch = SimpleNamespace(cuda=cuda, empty=Mock(), uint8=object())
        args = hold.parser().parse_args(['--gpus', '2'])
        with patch.dict('sys.modules', torch=torch), \
                patch.object(hold, 'scan', return_value=[2]), \
                patch.object(hold.time, 'monotonic', side_effect=[100, 100, 699, 700]), \
                patch.object(hold.time, 'sleep') as sleep, patch.object(hold, 'log'):
            self.assertEqual(hold.worker(args), 0)
        self.assertEqual(sum(call.args[0] for call in torch.empty.call_args_list), 512 * hold.MIB)
        self.assertEqual(sleep.call_count, 2)

    def test_parent_terminates_and_reaps_worker_on_interrupt(self):
        args = hold.parser().parse_args([])
        child = Mock()
        child.wait.side_effect = [KeyboardInterrupt, 0]
        child.poll.return_value = None
        with patch.object(hold, 'uuid_map', return_value=['GPU-test']), \
                patch.object(hold.Path, 'open', return_value=nullcontext(Mock())), \
                patch.object(hold.fcntl, 'flock'), \
                patch.object(hold.subprocess, 'Popen', return_value=child) as spawn:
            with self.assertRaises(KeyboardInterrupt):
                hold.reserve(args, [2])
        child.terminate.assert_called_once()
        self.assertEqual(child.wait.call_count, 2)
        self.assertEqual(spawn.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], 'GPU-test')

    def test_display_adapter_rejected(self):
        with patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                self.run_main(['--gpus', '3'])


if __name__ == '__main__':
    unittest.main()
