"""Exercise runtime/vk_reflex.c (NVIDIA Reflex through VK_NV_low_latency2) against a fake driver, without a GPU, a
window or game files. tests/vk_reflex_test.c is the harness around the real file: it reads one command per line and
prints the calls the driver stand-in got. Each case below is a script and the exact call list it must produce."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WAIT_NS = 100_000_000   # the sleep's wait cap (vk_reflex.c vk_reflex_sleep)

failures = []


def sc(gen=1):
    return 100 + gen


def mk(name, n, gen=1):
    return f'marker {name} {n} sc={sc(gen)}'


def setmode(low, boost=0, gen=1):
    return f'setmode low={low} boost={boost} sc={sc(gen)}'


def swapchain(latency, gen=1):
    return f'swapchain latency={latency} sc={sc(gen)}'


def frame_lines(n, gen=1, paced=False, presented=True):
    """What one game frame gives when the id of the frame being made is n: the frame n - 1 is presented (its end
    markers), then the sleep (only when paced) and the start markers of frame n."""
    lines = []
    if n > 1:
        lines += [mk('SIMULATION_END', n - 1, gen), mk('RENDERSUBMIT_START', n - 1, gen)]
    lines.append(f'begins {n - 1 if n > 1 else 0}')   # printed once vk_reflex_present_begins returned
    if n > 1 and presented:
        lines += [mk('RENDERSUBMIT_END', n - 1, gen), mk('PRESENT_START', n - 1, gen), f'present id={n - 1}',
                  mk('PRESENT_END', n - 1, gen)]
    if paced:
        lines += [f'sleep sc={sc(gen)}', f'wait ns={WAIT_NS}']
    return lines + [mk('SIMULATION_START', n, gen), mk('INPUT_SAMPLE', n, gen)]


def setup_lines(lines):
    return [x for x in lines if not x.startswith('proc ') and x != 'create_semaphore']


class Harness:
    def __init__(self, exe):
        self.exe = exe

    def run(self, script):
        res = subprocess.run([str(self.exe)], input='\n'.join(script) + '\n', capture_output=True, text=True,
                             check=False, timeout=60)
        if res.returncode != 0:
            raise SystemExit(f'harness failed ({res.returncode}): {res.stderr[-2000:]}')
        return res.stdout.splitlines()


def check(name, got, want):
    if got != want:
        failures.append(name)
        first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        print(f'FAIL {name}: {len(got)} lines, expected {len(want)}; first difference at {first}:\n'
              f'  got      {got[first:first + 3]}\n  expected {want[first:first + 3]}')
    else:
        print(f'ok   {name}')


DRIVER = ('setmode', 'sleep', 'marker', 'wait', 'present id')


def case_modes(h):
    """D and M: what each pair of settings gives the driver."""
    # D1: both off, 1,000 frames over 5 swapchains: no driver call, no latency info chained, nothing stale.
    script, want = ['reflex 0', 'report 0'], []
    for gen in (1, 2, 3, 4, 5):
        script += [f'gen {gen}', 'stale']
        want += [swapchain(0, gen), 'stale 0']
        script += ['frame'] * 200
        want += ['begins 0'] * 200
    got = setup_lines(h.run(script))
    check('D1 default path: 1000 frames, 5 swapchains, no driver call', got, want)

    # M1: the report alone: latency mode chained, the mode given with low = 0, the 7 markers with rising ids per
    # frame, and no sleep.
    got = setup_lines(h.run(['reflex 0', 'report 1', 'gen 1', 'stale'] + ['frame'] * 5))
    want = [swapchain(1), setmode(0, 0), 'stale 0']
    for n in range(1, 6):
        want += frame_lines(n)
    check('M1 report only: markers, mode low=0, no sleep', got, want)

    # M2: Reflex alone, as the maintainer's code: mode low = 1, a sleep and its wait each frame.
    got = setup_lines(h.run(['reflex 1', 'report 0', 'gen 1'] + ['frame'] * 5))
    want = [swapchain(1), setmode(1, 0)]
    for n in range(1, 6):
        want += frame_lines(n, paced=True)
    check('M2 Reflex on: mode low=1, a sleep each frame, the markers', got, want)

    # M3: both: the same calls as M2 (the report adds no call of its own before the timings read).
    got = setup_lines(h.run(['reflex 1', 'report 1', 'gen 1'] + ['frame'] * 5))
    check('M3 Reflex and report: as M2', got, want)

    # M2b: Boost.
    got = setup_lines(h.run(['reflex 2', 'report 0', 'gen 1', 'frame']))
    check('M2b Boost', got, [swapchain(1), setmode(1, 1)] + frame_lines(1, paced=True))

    # M4: the settings change the swapchain's need for latency mode: stale at each switch, and the swapchain made
    # again with or without it.
    script = ['reflex 0', 'report 0', 'gen 1', 'stale', 'report 1', 'stale', 'gen 2', 'stale', 'report 0', 'stale',
              'gen 3', 'stale', 'reflex 1', 'stale', 'gen 4', 'stale', 'reflex 0', 'stale']
    want = [swapchain(0, 1), 'stale 0', 'stale 1', swapchain(1, 2), setmode(0, 0, 2), 'stale 0', 'stale 1',
            swapchain(0, 3), 'stale 0', 'stale 1', swapchain(1, 4), setmode(1, 0, 4), 'stale 0', 'stale 1']
    check('M4 stale at each switch, the swapchain made with or without latency mode', setup_lines(h.run(script)), want)

    # M4b: Reflex switched while the report keeps the markers on: the same swapchain, only the mode changes.
    script = ['reflex 0', 'report 1', 'gen 1', 'frame', 'frame', 'reflex 1', 'stale', 'frame', 'reflex 0', 'stale',
              'frame']
    f3 = frame_lines(3, paced=True)
    f3.insert(f3.index(f'sleep sc={sc()}'), setmode(1, 0))   # the sleep applies the changed mode first
    f4 = frame_lines(4)
    f4.insert(f4.index(mk('SIMULATION_START', 4)), setmode(0, 0))
    want = [swapchain(1), setmode(0, 0)] + frame_lines(1) + frame_lines(2) + ['stale 0'] + f3 + ['stale 0'] + f4
    check('M4b Reflex switched with the report on: same swapchain, the mode changes', setup_lines(h.run(script)), want)

    # M5: frame generation on (its display thread presents): no marker, no sleep, whichever the settings.
    for reflex, report in ((0, 1), (1, 0), (1, 1)):
        got = setup_lines(h.run([f'reflex {reflex}', f'report {report}', 'fg 3', 'gen 1'] + ['frame'] * 20))
        got = [x for x in got if x.startswith(DRIVER) and not x.startswith('setmode')]
        check(f'M5 frame generation on (reflex {reflex}, report {report}): no marker, no sleep', got, [])

    # M6: report only with no present going out (a minimised window): the markers keep coming, nothing sleeps.
    got = setup_lines(h.run(['reflex 0', 'report 1', 'gen 1'] + ['nopresent'] * 6))
    want = [swapchain(1), setmode(0, 0)]
    for n in range(1, 7):
        want += frame_lines(n, presented=False)
    check('M6 report only, no present: markers each frame, no skip', got, want)

    # M7: Reflex on with no present going out: the sleep runs twice and is then skipped, as the maintainer's.
    got = setup_lines(h.run(['reflex 1', 'report 0', 'gen 1'] + ['nopresent'] * 6 + ['stats']))
    check('M7 Reflex, no present: two sleeps, then skipped', [x for x in got if x.startswith(('sleep', 'stats'))],
          [f'sleep sc={sc()}'] * 2 + ['stats slept=2 skipped=4 waiters=0 tried=1 id=6 mode=1'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', required=True)
    parser.add_argument('--deps', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'build/tests/vk-reflex')
    parser.add_argument('--override-dir', type=Path, help='a folder searched before runtime/ for vk_reflex.c (proofs)')
    parser.add_argument('--opt', default='-O0,-O2')
    args = parser.parse_args()
    include = args.deps / 'include' if (args.deps / 'include').is_dir() else args.deps
    args.out.mkdir(parents=True, exist_ok=True)
    for opt in args.opt.split(','):
        exe = args.out / f'reflex-{opt[1:]}.exe'
        cmd = [args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror']
        if args.override_dir:
            cmd += ['-I', str(args.override_dir)]
        cmd += ['-I', str(ROOT / 'runtime'), '-I', str(include), '-I', str(include / 'vma'),
                str(ROOT / 'tests/vk_reflex_test.c'), '-o', str(exe)]
        subprocess.run(cmd, check=True, timeout=120)
        print(f'--- {opt}')
        h = Harness(exe)
        for fn in (case_modes,):
            fn(h)
    if failures:
        print(f'{len(failures)} case(s) failed: ' + ', '.join(sorted(set(failures))))
        sys.exit(1)


if __name__ == '__main__':
    main()
