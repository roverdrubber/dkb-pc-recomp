"""Exercise runtime/vk_reflex.c (NVIDIA Reflex through VK_NV_low_latency2) against a fake driver, without a GPU, a
window or game files. tests/vk_reflex_test.c is the harness around the real file: it reads one command per line and
prints the calls the driver stand-in got. Each case below is a script and the exact call list it must produce."""
import argparse
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WAIT_NS = 100_000_000   # the sleep's wait cap (vk_reflex.c vk_reflex_sleep)
SEED = 20261211
FIRST = 31   # game frames for the first read: it is made at the 30th present of a frame with an id, which is frame 31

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

    # M8: a driver without vkGetLatencyTimingsNV: Reflex runs as the maintainer's (M2), the report adds no marker, no
    # latency swapchain and no read.
    got = setup_lines(h.run(['no_timings 1', 'reflex 1', 'report 1', 'gen 1'] + ['frame'] * 40))
    want = [swapchain(1), setmode(1, 0)]
    for n in range(1, 41):
        want += frame_lines(n, paced=True)
    check('M8 no timings function, Reflex on: as M2, nothing read', got, want)
    got = setup_lines(h.run(['no_timings 1', 'reflex 0', 'report 1', 'gen 1', 'stale'] + ['frame'] * 40))
    check('M8 no timings function, report only: nothing marked, nothing stale', got,
          [swapchain(0), 'stale 0'] + ['begins 0'] * 40)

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

    # R8: report on, Reflex on, then Reflex off (report still on), then both off, inside one period: the mode change
    # ends the period (a period names one mode): one line naming Reflex's mode, the sleeps counted, none after.
    first = ids(1, 30)
    clock = ['waitns 1999000'] + window_lines('setwin', first)
    script = ['report 1', 'reflex 1', 'gen 1'] + clock + ['frame'] * FIRST
    script += ['advance 2000000000', 'reflex 0'] + ['frame'] * 10 + ['advance 1000000000', 'report 0'] + ['frame'] * 5
    m = Model()
    m.add(first)
    got = [x for x in h.run(script) if x.startswith('report ')]
    check('R8 mode change and both off inside one period', got, ['report ' + m.line(1, 2.0, 31, 62_000_000, 0)])
    # R8b: Reflex on and both turned off at once: the line comes from the markers stopping, once.
    script = ['report 1', 'reflex 1', 'gen 1'] + clock + ['frame'] * FIRST
    script += ['advance 2000000000', 'reflex 0', 'report 0'] + ['frame'] * 5
    got = [x for x in h.run(script) if x.startswith('report ')]
    check('R8b both off at once ends the period once', got, ['report ' + m.line(1, 2.0, 31, 62_000_000, 0)])
    # R9: report only: the mode word is off, the sleep is never called, the mode is given again per swapchain.
    second = ids(31, 60)
    script = ['report 1', 'reflex 0', 'gen 1'] + clock + ['frame'] * FIRST
    # (the new swapchain's first frame has no present id, so the 30th present after it is one frame later)
    script += ['gen 2', 'advance 6000000000'] + window_lines('setwin', second) + ['frame'] * 31
    m = Model()
    m.add(first)
    m.add(second)
    got = [x for x in h.run(script) if x.startswith(('report ', 'sleep', 'setmode'))]
    want = [setmode(0, gen=1), setmode(0, gen=2), 'report ' + m.line(0, 6.0, 0, 0, 0)]
    check('R9 report only: off, no sleep, mode given per swapchain', got, want)
    # R9b: the period ends at 5 s of wall time, not before: 4.9 s later no line, 5.0 s later one.
    for gap, lines in ((4_900_000_000, 0), (5_000_000_000, 1)):
        script = ['report 1', 'reflex 0', 'gen 1'] + clock + ['frame'] * FIRST
        script += [f'advance {gap}'] + window_lines('setwin', second) + ['frame'] * 30
        got = [x for x in h.run(script) if x.startswith('report ')]
        check(f'R9b a gap of {gap / 1e9:.1f} s between two queries gives {lines} line(s)', [len(got)], [lines])
    # R10: the frames of M1 fed back as the driver's reports (the harness answers from the markers it was given):
    # lines with frames reported and the mode off, none missed.
    script = ['report 1', 'reflex 0', 'gen 1', 'echo 1'] + ['frame', 'advance 100000'] * 300 + ['advance 5000000000']
    script += ['frame'] * 30
    got = [x for x in h.run(script) if x.startswith('report ')]
    ok = bool(got) and all(': off, ' in g and re.search(r' (\d+) frames reported \(\d+ incomplete, 0 missed\)', g) and
                           int(re.search(r' (\d+) frames reported', g).group(1)) > 0 for g in got)
    check('R10 the frames of M1 fed back as reports give lines (off, N > 0, none missed)', [str(ok), str(len(got) > 0)],
          ['True', 'True'])
    # R11: no read and no line while the markers do not flow: both off, frame generation on (report only or both).
    for reflex, report, fg in ((0, 0, 0), (1, 0, 0), (0, 1, 3), (1, 1, 3)):
        script = [f'reflex {reflex}', f'report {report}', f'fg {fg}', 'gen 1', 'echo 1'] + ['frame'] * 200
        got = [x for x in h.run(script) if x.startswith(('report', 'timings'))]
        check(f'R11 no read, no line (reflex {reflex}, report {report}, fg {fg})', got, [])
    # R11b: Reflex alone (report 0) reads nothing either.
    got = [x for x in h.run(['reflex 1', 'report 0', 'gen 1', 'echo 1'] + ['frame'] * 200) if x.startswith('timings')]
    check('R11b Reflex without the report: no read', got, [])
    # R12: a release (the device goes) ends the open period with its line.
    script = ['report 1', 'reflex 0', 'gen 1'] + clock + ['frame'] * FIRST + ['advance 1000000000', 'release']
    m = Model()
    m.add(first)
    got = [x for x in h.run(script) if x.startswith('report ')]
    check('R12 a release ends the open period', got, ['report ' + m.line(0, 1.0, 0, 0, 0)])
    # R13: the report stopped for a while and started again: the ids it skipped in between are not "missed".
    far = ids(5001, 5030)
    script = ['report 1', 'reflex 0', 'gen 1'] + clock + ['frame'] * FIRST + ['report 0'] + ['frame'] * 5
    script += ['report 1'] + window_lines('setwin', far) + ['frame'] * 30 + ['advance 5000000000', 'report 0', 'frame']
    got = [x for x in h.run(script) if x.startswith('report ')]
    m1, m2 = Model(), Model(5000)
    m1.add(first)
    m2.add(far)
    check('R13 a restart does not count the stopped time as missed', got,
          ['report ' + m1.line(0, 0.0, 0, 0, 0), 'report ' + m2.line(0, 5.0, 0, 0, 0)])
    # R15: the read: the count first, then at most 64 reports (REPORT_WINDOW), in the present of every 30th frame with
    # an id (frame 31, 61, ...), before that frame's sleep; Reflex on with the report adds no other driver call.
    big = ids(1, 100)
    script = ['report 1', 'reflex 1', 'gen 1'] + window_lines('setwin', big) + ['frame'] * 65
    got = [x for x in h.run(script) if x.startswith(('timings', 'sleep', 'marker SIMULATION_START'))]
    want = []
    for n in range(1, 66):
        if n > 1 and (n - 1) % 30 == 0:
            want += ['timings count', 'timings fill 64']
        want += [f'sleep sc={sc()}', mk('SIMULATION_START', n)]
    check('R15 a read every 30 frames: the count, then at most 64 reports', got, want)
    # R17: every vkGetLatencyTimingsNV call is made inside the present (the present thread, the present lock held in
    # vk_present.c flip_locked), none from the game's thread or the sleep: the swapchain is externally synchronised
    # against vkAcquireNextImageKHR and vkQueuePresentKHR.
    for reflex in (0, 1):
        script = [f'reflex {reflex}', 'report 1', 'gen 1', 'echo 1'] + ['frame'] * 200 + ['timings_stats']
        check(f'R17 the read is made inside the present (reflex {reflex})', h.run(script)[-1:],
              ['timings present=12 other=0'])
    # R16: both settings go off during a sleep's wait: the period ends with that frame, not with the next one.
    script = ['report 1', 'reflex 1', 'gen 1'] + clock + ['frame'] * FIRST + ['off_in_wait 1', 'frame']
    m = Model()
    m.add(first)
    got = [x for x in h.run(script) if x.startswith('report ')]
    check('R16 settings off during the wait end the period at once', got,
          ['report ' + m.line(1, 0.0, 32, 32 * 2_000_000, 0)])
    # R14: a wait that ends at its cap counts as a sleep cut short; a wait that ends in time does not.
    script = ['report 1', 'reflex 1', 'gen 1', 'waitns 3000000'] + window_lines('setwin', first)
    script += ['wait T'] + ['frame'] * 10 + ['wait S'] + ['frame'] * 21 + ['advance 6000000000', 'report 0', 'frame']
    m = Model()
    m.add(first)
    got = [x for x in h.run(script) if x.startswith('report ')]
    check('R14 sleeps cut short are counted', got, ['report ' + m.line(1, 6.0, 31, 31 * 3_001_000, 10)])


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
        for fn in (case_modes, case_report):
            fn(h)
    if failures:
        print(f'{len(failures)} case(s) failed: ' + ', '.join(sorted(set(failures))))
        sys.exit(1)


if __name__ == '__main__':
    main()
