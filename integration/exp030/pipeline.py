"""Bounded CPU preparation with ordered delivery to one or two consumers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event
from time import perf_counter


def stream(names, producers, consume, stop):
    """One mutable processor per lane. Retire in order, replenish before service."""
    width = len(producers)
    if width not in (1, 2) or len(set(map(id, producers))) != width or not names:
        raise ValueError('Need a nonempty window and one or two independent producers')
    pending = {}
    with ExitStack() as stack:
        lanes = [stack.enter_context(ThreadPoolExecutor(max_workers=1)) for _ in producers]

        def enqueue(i):
            if i < len(names) and not stop.is_set():
                lane = i % width
                pending[i] = lanes[lane].submit(producers[lane], names[i], stop)

        try:
            for i in range(width):
                enqueue(i)
            for i, name in enumerate(names):
                if stop.is_set():
                    raise InterruptedError('Window cancelled')
                start = perf_counter()
                inputs, seconds = pending.pop(i).result()
                wait = perf_counter()-start
                enqueue(i+width)
                consume(name, inputs, seconds, wait)
                del inputs
        except BaseException:
            stop.set()
            for future in pending.values():
                future.cancel()
            raise


def paired(names, banks, consumers):
    """Two banks prepare independently. One bank fans out each item in lockstep.

    Consumers must treat all host inputs as read-only and finish using them
    before returning. This is an in-process interface, with no device IPC.
    """
    if len(consumers) != 2 or len(banks) not in (1, 2):
        raise ValueError('Expected two consumers')
    if len(set(id(p) for b in banks for p in b)) != sum(map(len, banks)):
        raise ValueError('Cannot share mutable producers across streams')
    stop = Event()

    def guarded(fn, *args):
        try:
            return fn(*args)
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=2) as pool:
        if len(banks) == 1:
            def both(*args):
                jobs = [pool.submit(guarded, fn, *args) for fn in consumers]
                for job in jobs:
                    job.result()
            stream(names, banks[0], both, stop)
        else:
            jobs = [pool.submit(guarded, stream, names, bank, fn, stop)
                    for bank, fn in zip(banks, consumers, strict=True)]
            for job in jobs:
                job.result()
