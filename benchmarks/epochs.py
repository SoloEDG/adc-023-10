"""Multi-epoch reuse versus the naive copy-per-epoch full-recompute reference.

Same machine, interpreter, inputs and measurement scope for both sides.
The reference copies the input batch every epoch and fully recomputes the
same-semantics update, retaining its per-epoch copies, statistics and
staging; the implementation holds the batch once and confirms each epoch.
Timing: both sides warmed, then five interleaved runs each, all samples
reported with the median.  Allocation peaks are independent: each side is
measured in a fresh interpreter process (warmed once, then traced), so
neither side's allocator state leaks into the other's peak.  Inter-epoch
statistics and staging count toward both sides.
"""
import json
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from arl.sampling import Actor
from arl.model import Policy
from arl.learner import TrainState, combine, update
from arl.epochs import update_epochs

SEED = 30
ACTORS = 16
EPISODES = 256
MAX_LENGTH = 64


def workload(actors=ACTORS, episodes=EPISODES, length=MAX_LENGTH, seed=SEED):
    """256 full episodes, at most 64 steps each, sampled under seed 30."""
    policy = Policy()
    out = []
    for i in range(actors):
        actor = Actor(i, seed=seed)
        for _ in range(episodes // actors):
            out.append(actor.sample(policy, length))
    return tuple(out)


def reference(state, fragments, epochs, lr=0.01, beta=0.9):
    """Naive same-semantics reference: copy the input and fully recompute every epoch."""
    current = state
    confirmed = []
    for _ in range(epochs):
        copied = tuple(f for f in fragments)  # genuinely copy the input every epoch
        current, results = update(current, copied, lr, beta)
        gradient = combine(results)
        confirmed.append((copied, results, gradient))
    return current, confirmed


SIDES = {'implementation': update_epochs, 'reference': reference}


def timed(runs=5):
    """Interleaved timing after warming both sides; every sample reported."""
    fragments = workload()
    for fn in SIDES.values():
        fn(TrainState(), fragments, 1)
    cases = []
    for epochs in (1, 2, 3, 4):
        samples = {name: [] for name in SIDES}
        for r in range(runs):
            order = SIDES.items() if r % 2 == 0 else reversed(SIDES.items())
            for name, fn in order:
                start = time.perf_counter()
                fn(TrainState(), fragments, epochs)
                samples[name].append(time.perf_counter() - start)
        cases.append({'epochs': epochs, 'seconds': samples,
            'median_seconds': {n: statistics.median(s) for n, s in samples.items()}})
    return fragments, cases


def peak(side, epochs):
    """Traced allocation peak of one side in this (fresh) interpreter."""
    fragments = workload()
    fn = SIDES[side]
    fn(TrainState(), fragments, epochs)  # warm the allocator before tracing
    tracemalloc.start()
    out = fn(TrainState(), fragments, epochs)
    current, high = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {'side': side, 'epochs': epochs, 'traced_peak_bytes': high,
            'traced_current_bytes': current, 'held': len(out[-1])}


def independent_peaks():
    """Each side's peak from a separate fresh process, same interpreter."""
    peaks = {}
    for epochs in (1, 2, 3, 4):
        row = {}
        for side in SIDES:
            out = subprocess.run([sys.executable, '-m', 'benchmarks.epochs',
                '--peak', side, str(epochs)], capture_output=True, text=True, check=True)
            row[side] = json.loads(out.stdout)
        peaks[epochs] = row
    return peaks


def main():
    fragments, cases = timed()
    peaks = independent_peaks()
    report = {'environment': platform.platform(), 'python': platform.python_version(),
        'seed': SEED, 'actors': ACTORS, 'episodes': EPISODES, 'max_length': MAX_LENGTH,
        'fragments': len(fragments),
        'transitions': sum(len(f.rows) for f in fragments),
        'scope': 'multi-epoch update only, inputs prebuilt, outputs retained; '
            'reference copies the input per epoch and fully recomputes with the same '
            'per-epoch statistics; peaks measured independently in fresh processes; '
            'inter-epoch statistics and staging counted for both sides',
        'cases': []}
    for case in cases:
        epochs = case['epochs']
        impl = case['median_seconds']['implementation']
        ref = case['median_seconds']['reference']
        impl_peak = peaks[epochs]['implementation']['traced_peak_bytes']
        ref_peak = peaks[epochs]['reference']['traced_peak_bytes']
        case['independent_peak_bytes'] = {'implementation': impl_peak, 'reference': ref_peak}
        case['median_not_above_reference'] = impl <= ref
        case['peak_not_above_reference'] = impl_peak <= ref_peak
        report['cases'].append(case)
    report['identical_final_state'] = all(
        update_epochs(TrainState(), fragments, e)[0] == reference(TrainState(), fragments, e)[0]
        for e in (1, 2, 3, 4))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--peak':
        print(json.dumps(peak(sys.argv[2], int(sys.argv[3]))))
    else:
        main()
