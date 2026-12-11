// SPDX-License-Identifier: GPL-3.0-or-later
// NVIDIA Reflex through VK_NV_low_latency2, without NVIDIA's SDK (DKB_REFLEX = 1, or 2 for Reflex with Boost; off by
// default, experimental): the driver holds the start of the game's next frame back until the GPU is about to need it,
// so the frame's input is read later and its work waits less in the queue, for less delay from input to the screen.
// It is the Vulkan path of NVIDIA's low-latency mode, the one Vulkan games and DXVK-NVAPI use on Windows and Linux.
// Ported from the Linux DLSS work of the fork's commit deb1f017 (runtime/vk_reflex.c there), with these changes: the
// markers also flow for the latency report alone (DKB_REFLEX_REPORT), nothing at all is called while both are off, the
// present carries no VkPresentIdKHR (the extension matches presents by the PRESENT_START marker), and PRESENT_END
// follows only the present whose start was marked.
//
// The device enables VK_NV_low_latency2 and VK_KHR_present_id wherever it has both (vk_device.c), and the swapchain is
// made with latency mode allowed (vk_present.c build_swapchain), so the setting needs no restart: allowed alone it
// does nothing. While markers flow (flowing(): Reflex on, or the report on):
// - after the game presented a frame (vk_backend.c vk_be_present, with Anti-Lag 2's input stage) that frame gets its
//   SIMULATION_END and RENDERSUBMIT_START markers; with Reflex on, vkLatencySleepNV then signals a timeline semaphore
//   when the next frame should start and the game's thread waits for it there (at most SLEEP_MAX_NS); the new frame
//   gets its SIMULATION_START and INPUT_SAMPLE markers;
// - on the present thread, right before the game's own frame is presented (vk_present.c flip_locked, where Anti-Lag 2
//   gives its present stage), RENDERSUBMIT_END and PRESENT_START; PRESENT_END follows the present. Made frames (frame
//   generation) carry tag 0 and get no marker: the driver matches a present to the most recent PRESENT_START that no
//   present took yet, and finds none for them, so they are frames with no id, as intended.
// The mode given to the driver is lowLatencyMode = Reflex on (so with only the report, "off": the markers and the
// driver's timing report work with the sleep mode off, which is how the report measures Reflex off). Once Reflex was
// on and is off again, the swapchain is told off once for each swapchain generation; with both off and Reflex never
// on, nothing of the extension is called, not even the function lookup (ready() waits for the first request).
//
// The game's frame here is the emulated game's frame: its simulation and its draws' recording run on the game's
// thread between two presents, so SIMULATION covers both, and RENDERSUBMIT is the step from the game's present to the
// present thread's blit. The driver only needs the markers in order and on the right frame numbers.
//
// Each present job keeps the game frame it was queued at. Anti-Lag 2 (vk_antilag.c) already carries one index through
// the present paths, so the two share one 64-bit tag: vk_latency_frame packs Anti-Lag's index in the low 32 bits and
// Reflex's in the high 32, and vk_latency_present hands each its own half. Assumption: neither index reaches 2^32
// (138 days at 360 fps); tests/vk_reflex_test.py cases A1 and A3 check the packing.
//
// The report: while markers flow, every REPORT_QUERY_FRAMES game frames vkGetLatencyTimingsNV is read on the game's
// thread (the driver keeps its last 64 frames, so the windows overlap), each frame is counted once, and every
// REPORT_PERIOD_NS a line says what the driver measured: the latency with Reflex off, on or with Boost.
//
// Locks: the swapchain belongs to the present lock (vk_present_lock, recursive), which is always taken before rm.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "platform/platform.h"

#ifdef VK_NV_low_latency2

#define SLEEP_MAX_NS 50000000ull   // a sleep the driver never ends (a swapchain gone meanwhile) gives up after 50 ms
#define REPORT_QUERY_FRAMES 30     // the driver keeps 64 frames (probe, 2026-12-11): a query every 30 frames overlaps
#define REPORT_WINDOW 64           // the most reports read in one query
#define REPORT_PERIOD_NS 5000000000ull
#define REPORT_CAP 4096            // spans kept per period; more are counted as dropped

// What one period of reports adds up to (microseconds). last_id outlives the period: it is the highest present id
// taken so far, so that overlapping queries count each frame once.
typedef struct {
    uint64_t last_id;
    uint32_t n, incomplete, missed, dropped;   // n: complete frames reported (kept or dropped), the others as named
    uint32_t in_to_gpu[REPORT_CAP], sim[REPORT_CAP];   // the kept frames' spans
    int32_t gpu_wait[REPORT_CAP];   // signed: the GPU can start on a frame's work before the driver's own start stamp
} ReflexAcc;

static int report_cmp(const void *a, const void *b) {
    const VkLatencyTimingsFrameReportNV *x = a, *y = b;
    return x->presentID < y->presentID ? -1 : x->presentID > y->presentID;
}
static uint32_t span_us(uint64_t from, uint64_t to) {
    return to - from > UINT32_MAX ? UINT32_MAX : (uint32_t)(to - from);
}
static int32_t signed_span_us(uint64_t from, uint64_t to) {
    int64_t d = (int64_t)(to - from);
    return d > INT32_MAX ? INT32_MAX : d < INT32_MIN ? INT32_MIN : (int32_t)d;
}

// Adds one window of reports. Rules (cases R1-R7 of tests/vk_reflex_test.py, against a plain model):
// - taken in presentID order, whatever order the driver gave them;
// - an id at or below last_id was counted by an earlier window (id 0, an empty entry, is below any last_id) and is
//   skipped; an id above last_id + 1 means frames the driver no longer had: the gap is added to `missed`;
// - last_id then moves to the id, also for an incomplete frame, so that it is not looked at again;
// - incomplete: any of the six timestamps the spans need is 0 (the frame was not yet finished, or lacked a marker), or
//   the input-to-GPU or simulation span would be negative; it counts in `incomplete` and in no average. The waiting
//   span (GPU start minus driver start) may be negative: measured on 2026-12-11 the GPU starts on a frame's work up to
//   0.5 ms before the driver's own start stamp for it, so it is averaged as it is, signed;
// - a complete frame beyond REPORT_CAP of the period counts in n and `dropped`, and is left out of the averages.
static void reflex_acc_add(ReflexAcc *a, const VkLatencyTimingsFrameReportNV *r, uint32_t n) {
    VkLatencyTimingsFrameReportNV sorted[REPORT_WINDOW > 256 ? REPORT_WINDOW : 256];
    if (n > sizeof sorted / sizeof *sorted) n = sizeof sorted / sizeof *sorted;
    memcpy(sorted, r, sizeof *r * n);
    qsort(sorted, n, sizeof *sorted, report_cmp);
    for (uint32_t i = 0; i < n; i++) {
        const VkLatencyTimingsFrameReportNV *f = &sorted[i];
        if (f->presentID <= a->last_id) continue;
        if (f->presentID > a->last_id + 1) a->missed += (uint32_t)(f->presentID - a->last_id - 1);
        a->last_id = f->presentID;
        int ok = f->inputSampleTimeUs && f->simStartTimeUs && f->simEndTimeUs && f->driverStartTimeUs &&
                 f->gpuRenderStartTimeUs && f->gpuRenderEndTimeUs && f->gpuRenderEndTimeUs >= f->inputSampleTimeUs &&
                 f->simEndTimeUs >= f->simStartTimeUs;
        if (!ok) {
            a->incomplete++;
            continue;
        }
        uint32_t k = a->n++ - a->dropped;   // the kept frames so far
        if (k >= REPORT_CAP) {
            a->dropped++;
            continue;
        }
        a->in_to_gpu[k] = span_us(f->inputSampleTimeUs, f->gpuRenderEndTimeUs);
        a->sim[k] = span_us(f->simStartTimeUs, f->simEndTimeUs);
        a->gpu_wait[k] = signed_span_us(f->driverStartTimeUs, f->gpuRenderStartTimeUs);
    }
}

static int u32_cmp(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}
static double mean_ms(const uint32_t *v, uint32_t k) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < k; i++) sum += v[i];
    return k ? (double)sum / (double)k / 1000.0 : 0.0;
}
static double mean_ms_signed(const int32_t *v, uint32_t k) {
    int64_t sum = 0;
    for (uint32_t i = 0; i < k; i++) sum += v[i];
    return k ? (double)sum / (double)k / 1000.0 : 0.0;
}

// The line of the period (the exact form is in docs/dkb-framegen.md). mode: 0 off (the report alone), 1 on, 2 on with
// Boost; the sleep counters are the period's. p95 is the value at index ceil(0.95 k) - 1 of the sorted kept frames.
static void reflex_acc_line(const ReflexAcc *a, int mode, double seconds, uint64_t sleeps, uint64_t slept_ns,
                            uint64_t cut_short, char *out, size_t cap) {
    uint32_t k = a->n - a->dropped;
    static uint32_t sorted[REPORT_CAP];   // used under rm only (the test is single-threaded)
    memcpy(sorted, a->in_to_gpu, sizeof *sorted * k);
    qsort(sorted, k, sizeof *sorted, u32_cmp);
    double p95 = k ? sorted[(k * 95u + 99u) / 100u - 1u] / 1000.0 : 0.0;
    snprintf(out, cap,
             "vk: NVIDIA Reflex: %.1f s: %s, %u frames reported (%u incomplete, %u missed): input to GPU done %.1f ms "
             "(p95 %.1f), simulation %.1f ms, waiting for the GPU %.1f ms; slept %.1f ms a frame, "
             "%llu sleeps cut short",
             seconds, mode == 2 ? "on with Boost" : mode ? "on" : "off", a->n, a->incomplete, a->missed,
             mean_ms(a->in_to_gpu, k), p95, mean_ms(a->sim, k), mean_ms_signed(a->gpu_wait, k),
             sleeps ? (double)slept_ns / (double)sleeps / 1e6 : 0.0, (unsigned long long)cut_short);
}

static struct {
    int tried, ready;
    PFN_vkSetLatencySleepModeNV sleep_mode;
    PFN_vkLatencySleepNV sleep;
    PFN_vkSetLatencyMarkerNV marker;
    PFN_vkGetLatencyTimingsNV timings;   // NULL when the driver lacks it: no report
    VkSemaphore sem;        // timeline semaphore the driver signals when the next frame should start
    uint64_t sem_value;
    int waiting;            // threads in the sleep's wait: the release leaves the semaphore to them
    int mode;               // the mode last given to the driver: 0 off, 1 on, 2 on with Boost
    uint64_t applied_gen;   // the swapchain generation it was given for (vk_present_latency_swapchain), 0 none
    int failed;             // the last vkSetLatencySleepModeNV failed: no marker until the mode or swapchain changes
    int ever_on;            // a nonzero mode was given: from then on an "off" has to be told, once per generation
    int flow;               // markers flowed when on() last ran: frames are numbered and tagged
    uint64_t frame;         // the number of the game frame being made now
    uint64_t since;         // the last number before markers last started or the mode last changed: frames up to it
                            // get no markers (their earlier markers went to the driver's earlier run)
    uint64_t last_present;  // the last frame number whose present stage was marked: they must grow
    uint64_t started;       // the frame whose PRESENT_START was given and whose PRESENT_END is due, 0 none
    uint64_t sleeps, slept_ns, timeouts, presents;   // sleeps, slept_ns, timeouts: this report period's
    ReflexAcc acc;          // this period's reports
    uint64_t period_ns;     // kern_now_ns() when the period opened (its first query), 0 no period open
    int period_mode;        // the mode of the last query: the line names it
    uint32_t query_frames;  // game frames since the last query
} R;
// Bumped by every vk_reflex_release (under rm): a thread that left the sleep's wait with another epoch than it entered
// with finds its device and state gone, and does nothing more.
static uint64_t epoch;
// For vk_reflex_submit_id, which runs under the queue lock and takes no Reflex lock (the order is queue lock, then
// nothing else): whether markers flowed on the swapchain when on() last ran (atomic), and the last submission id
// returned (guarded by the queue lock; reset by the release, when no submission can race it).
static int flow_flag;
static uint64_t last_submit_id;
static PlatMutex rm = PLAT_MUTEX_INIT;

// With rm held: the functions and the semaphore, once the device has the extensions.
static int ready(void) {
    if (R.tried) return R.ready;
    VkCtx *c = vk_ctx();
    if (!c || !c->device) return 0;   // asked before the device: not decided yet
    R.tried = 1;
    if (!c->has_low_latency2) return 0;
    R.sleep_mode = (PFN_vkSetLatencySleepModeNV)vkGetDeviceProcAddr(c->device, "vkSetLatencySleepModeNV");
    R.sleep = (PFN_vkLatencySleepNV)vkGetDeviceProcAddr(c->device, "vkLatencySleepNV");
    R.marker = (PFN_vkSetLatencyMarkerNV)vkGetDeviceProcAddr(c->device, "vkSetLatencyMarkerNV");
    R.timings = (PFN_vkGetLatencyTimingsNV)vkGetDeviceProcAddr(c->device, "vkGetLatencyTimingsNV");
    VkSemaphoreTypeCreateInfo ti = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                    .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 0};
    VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &ti};
    R.ready = R.sleep_mode && R.sleep && R.marker && vkCreateSemaphore(c->device, &si, NULL, &R.sem) == VK_SUCCESS;
    rt_log("vk: NVIDIA Reflex: %s", R.ready ? "available (VK_NV_low_latency2)" : "its functions are missing: off");
    return R.ready;
}

static int wanted(void) {
    int m = cfg_int("DKB_REFLEX");
    return m < 0 ? 0 : m > 2 ? 2 : m;
}
static int report_on(void) { return cfg_int("DKB_REFLEX_REPORT") != 0; }
static int flowing(void) { return wanted() > 0 || report_on(); }

static void give_mode(VkSwapchainKHR sc, int m, uint64_t gen) {
    VkLatencySleepModeInfoNV mi = {.sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
                                   .lowLatencyMode = m > 0, .lowLatencyBoost = m > 1,
                                   .minimumIntervalUs = 0};   // no limit of its own: the game's frame rate limit paces
    VkResult r = R.sleep_mode(vk_ctx()->device, sc, &mi);
    R.failed = r != VK_SUCCESS;
    if (R.failed) rt_log("vk: NVIDIA Reflex: vkSetLatencySleepModeNV failed (%d): no markers", (int)r);
    R.mode = m, R.applied_gen = gen;
    if (m) R.ever_on = 1;
}

// With rm held: the open period's line, then the period's counters start from nothing (the highest id counted stays).
static void report_close(void) {
    if (!R.period_ns) return;
    char line[640];
    double secs = (double)(kern_now_ns() - R.period_ns) / 1e9;
    reflex_acc_line(&R.acc, R.period_mode, secs, R.sleeps, R.slept_ns, R.timeouts, line, sizeof line);
    rt_log("%s", line);
    if (R.acc.dropped)
        rt_log("vk: NVIDIA Reflex: %u of the period's frames were left out of the averages (the period keeps %d)",
               R.acc.dropped, REPORT_CAP);
    uint64_t last = R.acc.last_id;
    memset(&R.acc, 0, sizeof R.acc);
    R.acc.last_id = last;
    R.sleeps = R.slept_ns = R.timeouts = 0;
    R.period_ns = 0;
}

// With the present lock and rm held, markers flowing on swapchain sc: every REPORT_QUERY_FRAMES frames the driver's
// last frames go into the period, and a period older than REPORT_PERIOD_NS is closed.
static void report_tick(VkSwapchainKHR sc) {
    if (!R.timings || ++R.query_frames < REPORT_QUERY_FRAMES) return;
    R.query_frames = 0;
    VkLatencyTimingsFrameReportNV rep[REPORT_WINDOW];
    VkGetLatencyMarkerInfoNV gi = {.sType = VK_STRUCTURE_TYPE_GET_LATENCY_MARKER_INFO_NV};
    R.timings(vk_ctx()->device, sc, &gi);
    uint32_t n = gi.timingCount < REPORT_WINDOW ? gi.timingCount : REPORT_WINDOW;
    uint64_t now = kern_now_ns();
    if (!R.period_ns) R.period_ns = now;
    R.period_mode = wanted();
    if (n) {
        for (uint32_t i = 0; i < n; i++) rep[i] = (VkLatencyTimingsFrameReportNV){
            .sType = VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV};
        gi.timingCount = n, gi.pTimings = rep;
        R.timings(vk_ctx()->device, sc, &gi);
        reflex_acc_add(&R.acc, rep, gi.timingCount < n ? gi.timingCount : n);
    }
    if (now - R.period_ns >= REPORT_PERIOD_NS) report_close();
}

// With the present lock and rm held, and neither Reflex nor the report wanted: the one thing allowed while off. When a
// nonzero mode was given before, the swapchain is told off once for the setting change and once for each new
// swapchain generation (a new swapchain starts in the driver's default, which is off, but the driver's state for the
// old one must not be assumed). Assumption: the driver's mode is per swapchain, so a generation already told off needs
// nothing more. Case D2 of tests/vk_reflex_test.py.
static void off(void) {
    R.flow = 0;
    report_close();   // markers stopped: the open period's line, once, and nothing after it
    if (!R.ever_on || !R.ready) return;
    uint64_t gen = 0;
    VkSwapchainKHR sc = vk_present_latency_swapchain(&gen);
    if (!sc || (R.mode == 0 && gen == R.applied_gen)) return;
    give_mode(sc, 0, gen);
    rt_log("vk: NVIDIA Reflex: off");
}

// With the present lock and rm held: the setting given to the driver for the swapchain of now (again for a new
// swapchain); the swapchain while markers flow, VK_NULL_HANDLE otherwise. Markers starting, or the mode changing, moves
// `since` up to the frame being made, so that a frame queued before keeps the no-marker rule.
static VkSwapchainKHR on_locked(void);
static VkSwapchainKHR on(void) {
    VkSwapchainKHR sc = on_locked();
    __atomic_store_n(&flow_flag, sc != VK_NULL_HANDLE, __ATOMIC_RELAXED);
    return sc;
}
static VkSwapchainKHR on_locked(void) {
    if (!flowing()) {
        off();
        return VK_NULL_HANDLE;
    }
    if (!ready()) return VK_NULL_HANDLE;
    uint64_t gen = 0;
    VkSwapchainKHR sc = vk_present_latency_swapchain(&gen);
    if (!sc) return VK_NULL_HANDLE;
    int m = wanted();
    if (!R.flow || m != R.mode || gen != R.applied_gen) {
        int started = !R.flow || m != R.mode;
        if (started) {
            report_close();   // a period names one mode: the old one's ends here
            R.since = R.frame;
            R.acc.last_id = R.frame;   // the frames before this belong to the earlier run
            R.query_frames = 0;
        }
        give_mode(sc, m, gen);
        if (started) rt_log("vk: NVIDIA Reflex: %s", m == 2 ? "on, with Boost" : m ? "on" : "off (report only)");
        R.flow = 1;
    }
    return R.failed ? VK_NULL_HANDLE : sc;
}

static void mark(VkSwapchainKHR sc, uint64_t id, VkLatencyMarkerNV m) {
    VkSetLatencyMarkerInfoNV mi = {.sType = VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV, .presentID = id, .marker = m};
    R.marker(vk_ctx()->device, sc, &mi);
}

// Only the device's capability: it resolves nothing (the menu asks every frame it is open).
int vk_reflex_available(void) {
    VkCtx *c = vk_ctx();
    return c && c->has_low_latency2;
}

uint64_t vk_reflex_frame(void) {
    plat_mutex_lock(&rm);
    uint64_t f = R.flow && R.frame > R.since ? R.frame : 0;
    plat_mutex_unlock(&rm);
    return f;
}

void vk_reflex_input(void) {
    plat_mutex_lock(&rm);
    // Neither wanted and Reflex never on: nothing to give, and nothing is resolved (case D1).
    int idle = !flowing() && !R.ever_on;
    if (idle) {
        R.flow = 0;
        report_close();   // the report alone was on and is off: its open period ends
        __atomic_store_n(&flow_flag, 0, __ATOMIC_RELAXED);
    }
    plat_mutex_unlock(&rm);
    if (idle) return;

    VkDevice dev = VK_NULL_HANDLE;
    VkSemaphore sem = VK_NULL_HANDLE;
    uint64_t value = 0, frame = 0, my_epoch;
    vk_present_lock();
    plat_mutex_lock(&rm);
    my_epoch = epoch;
    VkSwapchainKHR sc = on();
    if (sc) {
        if (R.frame > R.since) {   // the frame just presented by the game
            mark(sc, R.frame, VK_LATENCY_MARKER_SIMULATION_END_NV);
            mark(sc, R.frame, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
        }
        frame = ++R.frame;
        report_tick(sc);
        // The sleep only with Reflex on: the report alone marks the frames and leaves the pacing to the game.
        VkLatencySleepInfoNV si = {.sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV, .signalSemaphore = R.sem,
                                   .value = R.sem_value + 1};
        if (wanted() > 0 && R.sleep(vk_ctx()->device, sc, &si) == VK_SUCCESS) {
            value = ++R.sem_value, sem = R.sem, dev = vk_ctx()->device;
            R.waiting++;
        }
    }
    plat_mutex_unlock(&rm);
    vk_present_unlock();
    if (!frame) return;
    // The driver's sleep: outside both locks, so the present thread is not held up for its length.
    uint64_t dt = 0;
    VkResult r = VK_SUCCESS;
    if (sem) {
        uint64_t t0 = kern_now_ns();
        VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                                  .pSemaphores = &sem, .pValues = &value};
        r = vkWaitSemaphores(dev, &wi, SLEEP_MAX_NS);
        dt = kern_now_ns() - t0;
    }
    vk_present_lock();
    plat_mutex_lock(&rm);
    // A release during the wait took the device's state away, and left the semaphore to this thread: nothing more.
    if (epoch == my_epoch) {
        if (sem) {
            R.waiting--;
            R.sleeps++, R.slept_ns += dt, R.timeouts += r == VK_TIMEOUT;
        }
        sc = on();
        if (sc && frame > R.since) {
            mark(sc, frame, VK_LATENCY_MARKER_SIMULATION_START_NV);
            mark(sc, frame, VK_LATENCY_MARKER_INPUT_SAMPLE_NV);
        }
    }
    plat_mutex_unlock(&rm);
    vk_present_unlock();
}

void vk_reflex_present(uint64_t frame) {
    if (!frame) return;   // a made frame, or a frame queued while markers were off
    vk_present_lock();
    plat_mutex_lock(&rm);
    VkSwapchainKHR sc = on();
    // A frame up to `since` had its markers in the driver's earlier run; a number not above the last marked one is a
    // stale tag (present ids must grow).
    if (sc && frame > R.since && frame > R.last_present) {
        mark(sc, frame, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
        mark(sc, frame, VK_LATENCY_MARKER_PRESENT_START_NV);
        R.last_present = frame;
        R.started = frame;
    }
    plat_mutex_unlock(&rm);
    vk_present_unlock();
}

// With the present lock held (flip_locked), right after vkQueuePresentKHR. PRESENT_END only for the frame whose
// PRESENT_START was given, and only while the swapchain is the generation the mode was given for: a rebuilt swapchain
// has a fresh latency state and its first present would see an end without a start (case P7).
void vk_reflex_presented(uint64_t frame) {
    plat_mutex_lock(&rm);
    if (R.ready && frame == R.started) {
        R.started = 0;
        uint64_t gen = 0;
        VkSwapchainKHR sc = vk_present_latency_swapchain(&gen);
        if (sc && gen == R.applied_gen && !R.failed) {
            mark(sc, frame, VK_LATENCY_MARKER_PRESENT_END_NV);
            R.presents++;
        }
    }
    plat_mutex_unlock(&rm);
}

// The id for a submission of Reflex frame `frame` (vk.h). Assumption: submissions to the queue are made in the order
// the queue lock is taken, so an id above the last one returned is above every id on the queue: ids never decrease
// there (a part of frame N submitted after N+1's first tag stays untagged and inherits N+1's id, the known error).
// Cases S1-S8 of tests/vk_reflex_test.py check it against a plain model.
uint64_t vk_reflex_submit_id(uint64_t frame) {
    if (!frame || !__atomic_load_n(&flow_flag, __ATOMIC_RELAXED) || frame <= last_submit_id) return 0;
    return last_submit_id = frame;
}

// Before the device goes (vk_device.c vk_shutdown): the functions, the semaphore and the state belong to that device.
// A thread still in the sleep's wait keeps the semaphore (it is not destroyed here and is then lost with the device).
void vk_reflex_release(void) {
    plat_mutex_lock(&rm);
    VkCtx *c = vk_ctx();
    if (R.sem && c && c->device && !R.waiting) vkDestroySemaphore(c->device, R.sem, NULL);
    memset(&R, 0, sizeof R);
    epoch++;
    __atomic_store_n(&flow_flag, 0, __ATOMIC_RELAXED);
    last_submit_id = 0;
    plat_mutex_unlock(&rm);
}

#else   // Vulkan headers older than VK_NV_low_latency2: never available

int vk_reflex_available(void) { return 0; }
uint64_t vk_reflex_frame(void) { return 0; }
void vk_reflex_input(void) {}
void vk_reflex_present(uint64_t frame) { (void)frame; }
void vk_reflex_presented(uint64_t frame) { (void)frame; }
void vk_reflex_release(void) {}
uint64_t vk_reflex_submit_id(uint64_t frame) { (void)frame; return 0; }

#endif

// The one tag each present job keeps for both low-latency modes: Anti-Lag 2's index in the low 32 bits, Reflex's frame
// number in the high 32. Anti-Lag 2 sees exactly the value it saw before (below 2^32), its calls come in the same order
// (input before Reflex's input, its present stage before the present), and vk_antilag_present is never called with 0,
// as before when a made frame carried none.
uint64_t vk_latency_frame(void) { return (vk_antilag_frame() & 0xffffffffull) | vk_reflex_frame() << 32; }
void vk_latency_input(void) {
    vk_antilag_input();
    vk_reflex_input();
}
void vk_latency_present(uint64_t tag) {
    if (tag & 0xffffffffull) vk_antilag_present(tag & 0xffffffffull);
    if (tag >> 32) vk_reflex_present(tag >> 32);
}
void vk_latency_presented(uint64_t tag) {
    if (tag >> 32) vk_reflex_presented(tag >> 32);
}
