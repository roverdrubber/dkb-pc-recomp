"""Exercise runtime/vk_reflex.c (NVIDIA Reflex through VK_NV_low_latency2) against a fake driver, without a GPU,
a window or game files. tests/vk_reflex_test.c is the harness around the real file: it reads one command per line and
prints the calls the driver and Anti-Lag 2 stand-ins got. Each case below is a script and the exact call list it must
produce."""
import argparse
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261211
WAIT_NS = 50_000_000

failures = []


def sc(gen=1):
    return 100 + gen


def mk(name, n, gen=1):
    return f'marker {name} {n} sc={sc(gen)}'


def setmode(low, boost=0, gen=1):
    return f'setmode low={low} boost={boost} sc={sc(gen)}'


def input_lines(n, gen=1, mode=None, prev=True):
    """What vk_latency_input gives for the game frame n (frame n-1 was just presented by the game)."""
    lines = ['al_input']
    if mode is not None:
        lines.append(setmode(*mode, gen=gen))
    if n > 1 and prev:
        lines += [mk('SIMULATION_END', n - 1, gen), mk('RENDERSUBMIT_START', n - 1, gen)]
    lines += [f'sleep sc={sc(gen)}', f'wait ns={WAIT_NS}', mk('SIMULATION_START', n, gen), mk('INPUT_SAMPLE', n, gen)]
    return lines


def flip_lines(n, gen=1):
    return [mk('RENDERSUBMIT_END', n, gen), mk('PRESENT_START', n, gen), 'queue_present', mk('PRESENT_END', n, gen)]


def tag(n, al=0):
    return (n << 32) | al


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
        print(f'FAIL {name}: {len(got)} calls, expected {len(want)}; first difference at {first}:\n'
              f'  got      {got[first:first + 3]}\n  expected {want[first:first + 3]}')
    else:
        print(f'ok   {name}')


def case_present(h):
    """P: present markers and the setting."""
    on = ['reflex 1', 'gen 1']
    # P1: three inputs, then the flips of frames 1 and 2 in order.
    got = setup_lines(h.run(on + ['input'] * 3 + [f'flip {tag(1)}', f'flip {tag(2)}']))
    want = (input_lines(1, mode=(1, 0)) + input_lines(2) + input_lines(3) + flip_lines(1) + flip_lines(2))
    check('P1 markers of three frames and two flips', got, want)
    # P2: a made frame (tag 0) flipped between G1 and G2 gets no marker and no Anti-Lag call.
    got = setup_lines(h.run(on + ['input', 'input', f'flip {tag(1)}', 'flip 0', f'flip {tag(2)}']))
    want = (input_lines(1, mode=(1, 0)) + input_lines(2) + flip_lines(1) + ['queue_present'] + flip_lines(2))
    check('P2 made frame between two game frames', got, want)
    # P3: G1, G2, then G1 again (a stale tag): its second flip gets no marker.
    got = setup_lines(h.run(on + ['input'] * 3 + [f'flip {tag(1)}', f'flip {tag(2)}', f'flip {tag(1)}']))
    want = (input_lines(1, mode=(1, 0)) + input_lines(2) + input_lines(3) + flip_lines(1) + flip_lines(2) +
            ['queue_present'])
    check('P3 stale tag after a later frame', got, want)
    # P4: Reflex turned off between the input and the flip of G3: no present markers, the mode off once.
    got = setup_lines(h.run(on + ['input'] * 3 + ['reflex 0', f'flip {tag(3)}', 'input', 'input']))
    want = (input_lines(1, mode=(1, 0)) + input_lines(2) + input_lines(3) + [setmode(0), 'queue_present'] +
            ['al_input', 'al_input'])
    check('P4 off between input and flip', got, want)
    # P5: G2's tag was taken while on; Reflex goes off and on again before its flip. `since` covers it, the next
    # frame gets its full markers.
    got = setup_lines(h.run(on + ['input', 'input', 'reflex 0', 'input', 'reflex 1', 'input', f'flip {tag(2)}',
                                  f'flip {tag(3)}']))
    want = (input_lines(1, mode=(1, 0)) + input_lines(2) + ['al_input', setmode(0)] +
            ['al_input', setmode(1, 0), f'sleep sc={sc()}', f'wait ns={WAIT_NS}', mk('SIMULATION_START', 3),
             mk('INPUT_SAMPLE', 3)] + ['queue_present'] + flip_lines(3))
    check('P5 frame queued before an off/on of the setting', got, want)
    # P5b: a frame queued with tag 0 (while Reflex was off) and flipped after it was turned on: no marker.
    got = setup_lines(h.run(['gen 1', 'input', 'tag', 'reflex 1', 'flip 0', 'input', f'flip {tag(1)}']))
    want = ['al_input', 'tag 0', 'queue_present'] + input_lines(1, mode=(1, 0)) + flip_lines(1)
    check('P5b tag 0 flipped after turning on', got, want)
    # P6: reflex 2 gives the mode with Boost.
    got = setup_lines(h.run(['reflex 2', 'gen 1', 'input']))
    check('P6 Boost', got, input_lines(1, mode=(1, 1)))
    # P7: the swapchain is rebuilt between the present stage and the end of G2's present.
    got = setup_lines(h.run(on + ['input', 'input', f'present {tag(2)}', 'gen 2', f'presented {tag(2)}', 'input']))
    want = (input_lines(1, mode=(1, 0)) + input_lines(2) + [mk('RENDERSUBMIT_END', 2), mk('PRESENT_START', 2)] +
            input_lines(3, gen=2, mode=(1, 0)))
    check('P7 swapchain rebuilt during a present', got, want)
    # P8: headless (no latency swapchain): no driver call at all.
    got = setup_lines(h.run(['reflex 1', 'gen 0', 'input', 'input', f'flip {tag(1)}']))
    check('P8 headless', got, ['al_input', 'al_input', 'queue_present'])
    # P9: Anti-Lag 2's present stage comes before Reflex's, with the same flip.
    got = setup_lines(h.run(on + ['antilag 7', 'input', 'input', f'flip {tag(2, 7)}']))
    want = (input_lines(1, mode=(1, 0)) + input_lines(2) +
            ['al_present 7', mk('RENDERSUBMIT_END', 2), mk('PRESENT_START', 2), 'queue_present',
             mk('PRESENT_END', 2)])
    check('P9 Anti-Lag present stage first', got, want)


def case_default(h):
    """D: the default path is silent."""
    script = ['reflex 0', 'report 0']
    want = []
    for gen in (1, 2, 3, 4, 5):
        script.append(f'gen {gen}')
        for _ in range(200):
            script += ['input', 'flip 0']
            want += ['al_input', 'queue_present']
    check('D1 default path: 1000 frames, 5 generations', h.run(script), want)
    # D2: after one frame at reflex 1 the mode is told off once per generation change, nothing else.
    script = ['reflex 1', 'gen 1', 'input', f'flip {tag(1)}', 'reflex 0']
    want = (input_lines(1, mode=(1, 0)) + flip_lines(1))
    for gen in (1, 2, 3, 4):
        script.append(f'gen {gen}')
        for i in range(50):
            script += ['input', 'flip 0']
            want += ['al_input'] + ([setmode(0, gen=gen)] if i == 0 else []) + ['queue_present']
    got = setup_lines(h.run(script))
    check('D2 off after on: one mode call per generation', got, want)


def case_antilag(h):
    """A: Anti-Lag 2 unchanged by the shared tag."""
    got, want = [], []
    script = ['reflex 0', 'report 0']
    for v in (0, 1, 2, 0xFFFFFFFF):
        script += [f'antilag {v}', 'tag', f'flip {v}']
        want += [f'tag {v}'] + ([f'al_present {v}'] if v else []) + ['queue_present']
    got = h.run(script)
    check('A1 low half is Anti-Lag 2 index, never called with 0', got, want)
    # A1b: a tag with only Reflex's half (Anti-Lag 2 has no index for the frame) never reaches vk_antilag_present.
    got = setup_lines(h.run(['reflex 1', 'gen 1', 'antilag 0', 'input', 'input', f'flip {tag(2)}']))
    want = input_lines(1, mode=(1, 0)) + input_lines(2) + flip_lines(2)
    check('A1b Reflex-only tag: vk_antilag_present is not called with 0', got, want)
    rng = random.Random(SEED)
    steps = []
    for _ in range(500):
        op = rng.choice(('input', 'flip', 'antilag'))
        steps.append((op, rng.choice((0, 1, 2, rng.randrange(1, 1 << 32), 0xFFFFFFFF))))
    new, old, al = ['reflex 0'], [], 0
    for op, v in steps:
        if op == 'antilag':
            new.append(f'antilag {v}')
            al = v
        elif op == 'input':
            new.append('input')
            old.append('oinput')
        else:
            new += ['tag', f'flip {al}']
            old.append(f'oflip {al}')
    got = [x for x in h.run(new) if not x.startswith('tag ')]
    want = h.run(old)
    check('A2 call sequence through vk_latency_* equals the direct calls', got, want)
    # A3: the tag against lo & 0xffffffff | hi << 32, with Reflex's frame state set directly.
    script, want = [], []
    for _ in range(10000):
        lo = rng.getrandbits(64)
        hi = rng.choice((0, 1, rng.randrange(1 << 32), 0xFFFFFFFF))
        since = rng.choice((0, hi, max(hi - 1, 0), rng.randrange(1 << 32)))
        flow = rng.randrange(2)
        script += [f'antilag {lo}', f'setreflex {hi} {since} {flow}', 'tag']
        shown = hi if flow and hi > since else 0
        want.append(f'tag {(lo & 0xFFFFFFFF) | shown << 32}')
    check('A3 10000 random tags', h.run(script), want)


def case_wait(h):
    """W: the sleep's wait."""
    got = setup_lines(h.run(['reflex 1', 'gen 1', 'wait T', 'input', 'stats']))
    want = input_lines(1, mode=(1, 0)) + ['stats sleeps=1 timeouts=1 waiting=0 tried=1 frame=1 mode=1']
    check('W1 a wait that times out gives up at 50 ms and is counted', got, want)
    got = setup_lines(h.run(['reflex 1', 'gen 1', 'release_in_wait 1', 'input', 'stats']))
    want = (['al_input', setmode(1, 0), f'sleep sc={sc()}', f'wait ns={WAIT_NS}'] +
            ['stats sleeps=0 timeouts=0 waiting=0 tried=0 frame=0 mode=0'])
    check('W2 a release during the wait keeps the semaphore and resets the state', got, want)


def submit_script(events):
    """events: ('flow', 0|1) or ('submit', frame) or ('release',) in queue order; returns the script and the ids."""
    script = []
    for e in events:
        script.append(' '.join(str(x) for x in e))
    return script


def case_submit(h):
    """S: the id chained to each submission (VkLatencySubmissionPresentIdNV), in queue order."""
    def run(name, events, want):
        got = [x for x in h.run(submit_script(events)) if x.startswith('id ')]
        check(name, got, [f'id {i}' for i in want])
    on = [('flow', 1)]
    run('S1 synchronous replay', on + [('submit', f) for f in (1, 1, 1, 2, 2, 3)], (1, 0, 0, 2, 0, 3))
    run('S2 asynchronous: the blit of frame 1 after frame 2 was tagged', on + [('submit', 2), ('submit', 1)], (2, 0))
    run('S3 markers off', [('flow', 0)] + [('submit', f) for f in (1, 2, 3)], (0, 0, 0))
    run('S4 recorder submits a part of 4 after 5 was tagged', on + [('submit', 5), ('submit', 4)], (5, 0))
    run('S5 on, off, on', on + [('submit', 6), ('flow', 0), ('submit', 7), ('flow', 1), ('submit', 8)], (6, 0, 8))
    run('S6 release then a new device', on + [('submit', 5), ('release',), ('flow', 1), ('submit', 1), ('submit', 2)],
        (5, 1, 2))
    run('S7 frame 0 while markers flow', on + [('submit', 0), ('submit', 0)], (0, 0))
    rng = random.Random(SEED)
    events, want, last, flow, base = [], [], 0, 0, 0
    for _ in range(10000):
        if rng.random() < 0.1:
            flow = rng.randrange(2)
            events.append(('flow', flow))
        base += rng.choice((0, 0, 1, 1, 2))   # frames rise, with repeats and late parts of earlier frames
        f = max(0, base + rng.choice((-3, -1, 0, 0, 0, 1)))
        events.append(('submit', f))
        if flow and f > 0 and f > last:
            last = f
            want.append(f)
        else:
            want.append(0)
    run('S8 10000 random (frame, flow) pairs against a plain model', events, want)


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
        for fn in (case_present, case_default, case_antilag, case_wait, case_submit):
            fn(h)
    if failures:
        print(f'{len(failures)} case(s) failed: ' + ', '.join(sorted(set(failures))))
        sys.exit(1)


if __name__ == '__main__':
    main()
