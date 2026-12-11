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
    # The game thread's step takes no present lock either: the present thread holds it across a present that can
    # block on the display, and the default path must not wait behind it (vk_reflex.c vk_reflex_input, `idle`).
    check('D1 default path: 1000 frames, 5 generations', h.run(script + ['input_locks']), want + ['input_locks 0'])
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


CAP = 4096


def rep(i, **zero):
    """A complete frame report for present id i (microseconds); keyword zero=0 clears one field."""
    inp = 1_000_000 + i * 16_000 + (i * 7919) % 1000
    ss = inp + 10 + i % 5
    se = ss + 1_000 + (i % 7) * 100
    ds = se + 200 + (i % 3) * 10
    gs = ds + 500 + (i % 11) * 50
    ge = gs + 4_000 + (i % 13) * 100
    f = dict(id=i, inp=inp, ss=ss, se=se, ds=ds, gs=gs, ge=ge)
    f.update(zero)
    return f


FIELDS = ('id', 'inp', 'ss', 'se', 'ds', 'gs', 'ge')


def window_lines(cmd, win):
    return [f'{cmd} {len(win)}'] + [' '.join(str(r[k]) for k in FIELDS) for r in win]


class Model:
    """The plainly correct accumulator: a list of kept spans, one report at a time."""

    def __init__(self, last_id=0):
        self.last_id, self.n, self.incomplete, self.missed, self.dropped = last_id, 0, 0, 0, 0
        self.spans = []

    def add(self, win):
        for r in sorted(win, key=lambda r: r['id']):
            if r['id'] <= self.last_id:
                continue
            if r['id'] > self.last_id + 1:
                self.missed += r['id'] - self.last_id - 1
            self.last_id = r['id']
            ok = (all(r[k] for k in ('inp', 'ss', 'se', 'gs', 'ge')) and r['ge'] >= r['inp'] and r['se'] >= r['ss'] and
                  r['gs'] >= r['inp'])
            if not ok:
                self.incomplete += 1
                continue
            self.n += 1
            if len(self.spans) < CAP:
                self.spans.append((r['ge'] - r['inp'], r['se'] - r['ss'], r['gs'] - r['inp']))
            else:
                self.dropped += 1

    def line(self, mode, secs, sleeps, slept_ns, cut):
        def mean(xs):
            return sum(xs) / len(xs) / 1000.0 if xs else 0.0

        xs = sorted(s[0] for s in self.spans)
        p95 = xs[-(-len(xs) * 95 // 100) - 1] / 1000.0 if xs else 0.0
        return (f'vk: NVIDIA Reflex: {secs:.1f} s: {("off", "on", "on with Boost")[mode]}, {self.n} frames reported '
                f'({self.incomplete} incomplete, {self.missed} missed): input to GPU done '
                f'{mean([s[0] for s in self.spans]):.1f} ms (p95 {p95:.1f}), simulation '
                f'{mean([s[1] for s in self.spans]):.1f} ms, input to GPU start '
                f'{mean([s[2] for s in self.spans]):.1f} ms; '
                f'slept {(slept_ns / sleeps / 1e6 if sleeps else 0.0):.1f} ms a frame, {cut} sleeps cut short')

    def stats(self):
        return f'acc n={self.n} incomplete={self.incomplete} missed={self.missed} dropped={self.dropped} ' \
               f'last_id={self.last_id}'


def acc_run(h, windows, mode=1, secs=5.0, sleeps=3, slept_ns=7_500_000, cut=1):
    """Feeds the windows to the harness's accumulator and returns (its line and counters, the model's)."""
    script = ['acc_reset']
    m = Model()
    for w in windows:
        script += window_lines('accwin', w)
        m.add(w)
    script.append(f'accline {mode} {secs} {sleeps} {slept_ns} {cut}')
    got = h.run(script)
    return got, ['line ' + m.line(mode, secs, sleeps, slept_ns, cut), m.stats()], m


def case_report(h):
    """R: the latency report."""
    def one(name, windows, **kw):
        got, want, m = acc_run(h, windows, **kw)
        check(name, got, want)
        return got, m

    ids = lambda a, b: [rep(i) for i in range(a, b + 1)]
    _, m = one('R1 overlapping windows count each frame once', [ids(1, 30), ids(1, 60)])
    assert m.n == 60 and m.incomplete == 0 and m.missed == 0
    a, _ = one('R2 in order', [ids(1, 30), ids(31, 60)])
    b, _ = one('R2 reversed', [ids(1, 30), list(reversed(ids(31, 60)))])
    check('R2 order does not matter', b, a)
    _, m = one('R3 a frame with no GPU end is incomplete', [ids(1, 44), [rep(45, ge=0)], ids(46, 60)])
    assert m.incomplete == 1 and m.n == 59
    _, m = one('R4 a frame with no input sample is incomplete', [ids(1, 30), [rep(31, inp=0)]])
    assert m.incomplete == 1
    _, m = one('R4b a frame with a span below zero is incomplete', [ids(1, 5), [rep(6, ge=1)]])
    assert m.incomplete == 1
    got, m = one('R5 5000 frames in one period', [ids(i, min(i + 63, 5000)) for i in range(1, 5001, 64)])
    assert m.n == 5000 and m.dropped == 5000 - CAP, (m.n, m.dropped)
    # R4c: the driver's own start stamp is not read: a frame whose GPU start is before it (as it is when the game
    # submits during its simulation), or whose stamp is 0, is complete and gives the same line as the plain frame.
    plain, _ = one('R4c plain frame', [ids(1, 9)])
    early, _ = one('R4c GPU start before the driver start', [ids(1, 5), [rep(6, ds=rep(6)['gs'] + 900)], ids(7, 9)])
    nostamp, _ = one('R4c no driver start', [ids(1, 5), [rep(6, ds=0)], ids(7, 9)])
    check('R4c the driver start changes nothing', early, plain)
    check('R4c a missing driver start changes nothing', nostamp, plain)
    _, m = one('R4d a frame with the GPU start before the input sample is incomplete',
               [ids(1, 5), [rep(6, gs=rep(6)['inp'] - 1)], ids(7, 9)])
    assert m.incomplete == 1
    _, m = one('R6 frames the driver no longer had are counted missed', [ids(1, 30), ids(71, 100)])
    assert m.missed == 40
    # R7: 2000 random windows, overlapping, unordered, 3% zeros, in chunks that each get their own line.
    rng = random.Random(SEED)
    script, want, nxt = [], [], 1
    for _ in range(100):
        m, wins = Model(), []
        script.append('acc_reset')
        for _ in range(20):
            lo = max(1, nxt - rng.randrange(0, 40))
            hi = lo + rng.randrange(1, 64)
            nxt = max(nxt, hi) + rng.choice((0, 0, 0, 1, 5))
            win = []
            for i in range(lo, hi + 1):
                z = {k: 0 for k in FIELDS[1:] if rng.random() < 0.03 / 3}   # about 3% of the frames have a zero
                win.append(rep(i, **z))
            rng.shuffle(win)
            script += window_lines('accwin', win)
            m.add(win)
        mode, secs = rng.randrange(3), rng.choice((5.0, 5.04, 5.06, 7.5))
        sl, sn, cut = rng.randrange(0, 100), rng.randrange(0, 10**9), rng.randrange(0, 5)
        script.append(f'accline {mode} {secs} {sl} {sn} {cut}')
        want += ['line ' + m.line(mode, secs, sl, sn, cut), m.stats()]
    check('R7 2000 random windows against the plain model', h.run(script), want)

    # R8: report on, Reflex on, then Reflex off (report still on), then both off, inside one period: one line naming
    # the mode of the last query, the sleeps counted, none after both are off.
    first = ids(1, 30)
    script = ['report 1', 'reflex 1', 'gen 1', 'waitns 1999000'] + window_lines('setwin', first) + ['input'] * 30
    script += ['advance 2000000000', 'reflex 0'] + ['input'] * 10 + ['advance 1000000000', 'report 0'] + ['input'] * 5
    m = Model()
    m.add(first)
    got = [x for x in h.run(script) if x.startswith('report ')]
    check('R8 mode change and both off inside one period', got, ['report ' + m.line(1, 2.0, 30, 60_000_000, 0)])
    # R8b: Reflex on and both turned off at once: the line comes from the markers stopping, once.
    script = ['report 0', 'reflex 1', 'gen 1', 'waitns 1999000'] + window_lines('setwin', first) + ['input'] * 30
    script += ['advance 2000000000', 'reflex 0'] + ['input'] * 5
    got = [x for x in h.run(script) if x.startswith('report ')]
    check('R8b Reflex off ends its period once', got, ['report ' + m.line(1, 2.0, 30, 60_000_000, 0)])
    # R9: report only: the mode word is off, the sleep is never called, the mode is told off once per generation.
    second = ids(31, 60)
    script = ['report 1', 'reflex 0', 'gen 1', 'waitns 1999000'] + window_lines('setwin', first) + ['input'] * 30
    script += ['gen 2', 'advance 6000000000'] + window_lines('setwin', second) + ['input'] * 30
    m = Model()
    m.add(first)
    m.add(second)
    got = [x for x in h.run(script) if x.startswith(('report ', 'sleep', 'setmode'))]
    want = [setmode(0, gen=1), setmode(0, gen=2), 'report ' + m.line(0, 6.0, 0, 0, 0)]
    check('R9 report only: off, no sleep, mode told once per generation', got, want)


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
        for fn in (case_present, case_default, case_antilag, case_wait, case_submit, case_report):
            fn(h)
    if failures:
        print(f'{len(failures)} case(s) failed: ' + ', '.join(sorted(set(failures))))
        sys.exit(1)


if __name__ == '__main__':
    main()
