// NVIDIA Reflex through VK_NV_low_latency2, without NVIDIA's Streamline (DKB_REFLEX = 0 off, 1 on, 2 on + boost; off by
// default): the driver paces the game's frames so that the CPU starts one as late as it can and the frame waits less
// in the queue, for less delay from input to the screen. A C rewrite of Hookshot's gpu/vk/vk_reflex.cpp and
// vk_reflex.h (https://git.notrexed.dev/Hookshot/Hookshot @ fab8cb37641714bd839ae83c2a7bc582bedc4d70,
// GPL-3.0-or-later).
//
// While the setting is on, the swapchain is made with latency mode on (VkSwapchainLatencyCreateInfoNV) and its sleep
// mode is set from the setting; turning the setting on or off makes the swapchain again at the next present
// (vk_reflex_swapchain_stale, vk_present.c present_image). Off is the game as without Reflex: no latency mode, no
// markers, no sleep, no present ids. The device's extensions are enabled whenever it has them (vk_device.c), so the
// setting needs no restart: enabled alone they do nothing.
//
// Each frame gives the driver markers with the present's id: SIMULATION_START and INPUT_SAMPLE once the sleep returns,
// SIMULATION_END and RENDERSUBMIT_START when the game presents (vk_backend.c vk_be_present), RENDERSUBMIT_END when the
// frame's blit is submitted (vk_present.c present_image), PRESENT_START right before vkQueuePresentKHR and PRESENT_END
// after it (vk_present.c flip_locked). The sleep after the game's present waits until the driver wants the next frame
// to start; with the sleep mode off it returns at once.
//
// The game thread and the present thread are not the same: the frame's id is taken at the game's present
// (vk_reflex_present_begins) and travels with the present job, as the Anti-Lag index does, to the markers and the
// present on the present thread. A present id is given only if it is above the last one presented. A sleep is skipped
// after two in a row with no present between (a minimised window), so it never costs 100 ms a frame for nothing.
// What the markers stand for is approximate: under asynchronous replay (DKB_REPLAY_ASYNC) the present is up to a frame
// behind the game's simulation.
//
// With frame generation on, presents come from the display thread: Reflex is not used then (Hookshot does the same).
//
// DKB_REFLEX_REPORT = 1 gives the same markers with the sleep mode off, so the driver's own latency report can be read
// for the game as it runs unpaced (the report itself: reflex_acc_add below). Reflex off with the report on is "report
// only": a swapchain with latency mode, the markers, lowLatencyMode = 0, and no sleep (the markers alone do not pace
// the game: measured on the probe and on the earlier branch). The two-sleeps-without-a-flip rule still guards the
// sleep; it does not skip the markers of a report-only frame.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "platform/platform.h"

#ifdef VK_NV_low_latency2

// The report: with the report on and markers flowing, every REPORT_QUERY_FRAMES presents of a game frame
// vkGetLatencyTimingsNV is read on the present thread (vk_reflex_presented). Assumption: the driver keeps its last 64
// frames (probed on driver 595.112.07), so a read every 30 frames overlaps the one before and a frame is seen twice;
// reflex_acc_add counts each id once and counts a gap (frame numbers the driver did not report) as missed instead of
// hiding it. Every REPORT_PERIOD_NS a line says what the driver measured, and a period ends earlier at a mode change
// and when the markers stop.
#define REPORT_QUERY_FRAMES 30     // game frames presented between two reads
#define REPORT_WINDOW 64           // the most reports read in one query
#define REPORT_PERIOD_NS 5000000000ull
#define REPORT_CAP 4096            // spans kept per period; more are counted as dropped

// What one period of reports adds up to (microseconds). last_id outlives the period: it is the highest present id
// taken so far, so that overlapping queries count each frame once.
typedef struct {
    uint64_t last_id;
    uint32_t n, incomplete, missed, dropped;   // n: complete frames reported (kept or dropped), the others as named
    uint32_t in_to_gpu[REPORT_CAP], sim[REPORT_CAP], gpu_start[REPORT_CAP];   // the kept frames' spans
} ReflexAcc;

static int report_cmp(const void *a, const void *b) {
    const VkLatencyTimingsFrameReportNV *x = a, *y = b;
    return x->presentID < y->presentID ? -1 : x->presentID > y->presentID;
}
static uint32_t span_us(uint64_t from, uint64_t to) {
    return to - from > UINT32_MAX ? UINT32_MAX : (uint32_t)(to - from);
}

// Adds one window of reports. Rules (cases R1-R7 of tests/vk_reflex_test.py, against a plain model):
// - taken in presentID order, whatever order the driver gave them;
// - an id at or below last_id was counted by an earlier window (id 0, an empty entry, is below any last_id) and is
//   skipped; an id above last_id + 1 means frame numbers the driver did not report: the gap is added to `missed`;
// - last_id then moves to the id, also for an incomplete frame, so that it is not looked at again;
// - incomplete: any of the five timestamps the spans read (input sample, simulation start and end, GPU start and end)
//   is 0 (the frame was not yet finished, or lacked a marker), or a span would be negative; it counts in `incomplete`
//   and in no average. driverStartTimeUs is not read: the game submits most of a frame's GPU work during its
//   simulation, before the present that the driver's stamp belongs to, so GPU start minus driver start is often
//   negative and says nothing;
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
        int ok = f->inputSampleTimeUs && f->simStartTimeUs && f->simEndTimeUs && f->gpuRenderStartTimeUs &&
                 f->gpuRenderEndTimeUs && f->gpuRenderEndTimeUs >= f->inputSampleTimeUs &&
                 f->simEndTimeUs >= f->simStartTimeUs && f->gpuRenderStartTimeUs >= f->inputSampleTimeUs;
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
        a->gpu_start[k] = span_us(f->inputSampleTimeUs, f->gpuRenderStartTimeUs);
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

// The line of the period (its form is in docs/dkb-framegen.md, "NVIDIA Reflex latency report"). mode: 0 off (the
// report alone), 1 on, 2 on with Boost; the sleep counters are the period's. p95 is the value at index
// ceil(0.95 k) - 1 of the sorted kept frames.
static void reflex_acc_line(const ReflexAcc *a, int mode, double seconds, uint64_t sleeps, uint64_t slept_ns,
                            uint64_t cut_short, char *out, size_t cap) {
    uint32_t k = a->n - a->dropped;
    static uint32_t sorted[REPORT_CAP];   // used with rl held only (the test is single-threaded)
    memcpy(sorted, a->in_to_gpu, sizeof *sorted * k);
    qsort(sorted, k, sizeof *sorted, u32_cmp);
    double p95 = k ? sorted[(k * 95u + 99u) / 100u - 1u] / 1000.0 : 0.0;
    snprintf(out, cap,
             "vk: NVIDIA Reflex: %.1f s: %s, %u frames reported (%u incomplete, %u missed): input to GPU done %.1f ms "
             "(p95 %.1f), simulation %.1f ms, input to GPU start %.1f ms; slept %.1f ms a frame, "
             "%llu sleeps cut short",
             seconds, mode == 2 ? "on with Boost" : mode ? "on" : "off", a->n, a->incomplete, a->missed,
             mean_ms(a->in_to_gpu, k), p95, mean_ms(a->sim, k), mean_ms(a->gpu_start, k),
             sleeps ? (double)slept_ns / (double)sleeps / 1e6 : 0.0, (unsigned long long)cut_short);
}

static struct {
    int tried, ready;
    PFN_vkSetLatencySleepModeNV set_mode;
    PFN_vkLatencySleepNV sleep;
    PFN_vkSetLatencyMarkerNV marker;
    PFN_vkGetLatencyTimingsNV timings;   // the driver's latency report (REPORT_*)
    VkSemaphore wake;                // timeline: the sleep's end
    uint64_t wake_value;
    int waiters;                     // threads in vkWaitSemaphores on wake (vk_reflex_release waits for them)
    VkSwapchainLatencyCreateInfoNV latency_info;   // chained into the swapchain being made
    VkPresentIdKHR pid;              // chained into the present
    uint64_t pid_value;              // what pid points at: only the present thread touches it, under the present lock
    VkSwapchainKHR swapchain;
    uint64_t generation;             // a sleep may finish after its swapchain was replaced
    int latency_next;                // the swapchain being made has latency mode on
    int latency;                     // the current one has
    int mode;                        // as set on the swapchain, -1 none
    int frame_marked;                // this frame's start markers were given: its other markers count
    int unsent;                      // sleeps since the last present went out
    uint64_t slept, skipped;         // sleeps run and sleeps skipped (logged every 1800 frames)
    int fg_logged;
    uint64_t id;                     // the id of the frame being made (the game thread's)
    uint64_t last_presented;         // the last id given to a present
    // The report (reflex_acc_add): this period's reports, its start (0: none open) and mode, and what the sleeps did.
    ReflexAcc acc;
    uint64_t period_ns;
    int period_mode;
    int reading;                     // a read happened since the markers last stopped (the first one sets the base id)
    uint32_t query_frames;           // frames since the last read
    uint64_t p_sleeps, p_slept_ns, p_cut;   // the period's sleeps run, the time they waited, those cut at the cap
} R;
static PlatMutex rl = PLAT_MUTEX_INIT;

static VkDevice device_now(void) {
    VkCtx *c = vk_ctx();
    return c ? c->device : VK_NULL_HANDLE;
}

// With rl held: the functions and the semaphore, once the device has the extensions and the feature.
static int ready(void) {
    if (R.tried) return R.ready;
    VkCtx *c = vk_ctx();
    if (!c || !c->device) return 0;   // asked before the device: not decided yet
    R.tried = 1;
    if (!c->has_low_latency2) return 0;
    R.set_mode = (PFN_vkSetLatencySleepModeNV)vkGetDeviceProcAddr(c->device, "vkSetLatencySleepModeNV");
    R.sleep = (PFN_vkLatencySleepNV)vkGetDeviceProcAddr(c->device, "vkLatencySleepNV");
    R.marker = (PFN_vkSetLatencyMarkerNV)vkGetDeviceProcAddr(c->device, "vkSetLatencyMarkerNV");
    R.timings = (PFN_vkGetLatencyTimingsNV)vkGetDeviceProcAddr(c->device, "vkGetLatencyTimingsNV");
    VkSemaphoreTypeCreateInfo tc = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                    .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo sc = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tc};
    // R.timings is not part of the rule: a driver without it still runs Reflex, only the report (report_on) is off.
    R.ready = R.set_mode && R.sleep && R.marker && vkCreateSemaphore(c->device, &sc, NULL, &R.wake) == VK_SUCCESS;
    R.id = 1;
    rt_log("vk: NVIDIA Reflex: %s", R.ready ? "available (VK_NV_low_latency2)" : "its functions are missing: off");
    return R.ready;
}

// The setting, 0 to 2.
static int wanted_mode(void) {
    int v = cfg_int("DKB_REFLEX");
    return v < 0 ? 0 : v > 2 ? 2 : v;
}

// DKB_REFLEX_REPORT: the driver's latency report is wanted (it needs the markers, not the sleep) and the driver has
// vkGetLatencyTimingsNV. Without that function it is off, and so are the markers it alone would have given.
static int report_on(void) { return R.timings && cfg_int("DKB_REFLEX_REPORT") != 0; }

// The markers go to the driver: Reflex is on, or only the report is.
static int marking(void) { return wanted_mode() > 0 || report_on(); }

// With rl held: markers wanted, the extension and its feature, a swapchain made with latency mode, and no frame
// generation (its own display thread presents).
static int on(void) {
    if (!ready() || !R.swapchain || !R.latency || !marking()) return 0;
    if (vk_fg_mode()) {
        if (!R.fg_logged) rt_log("vk: NVIDIA Reflex: not used with frame generation");
        R.fg_logged = 1;
        return 0;
    }
    R.fg_logged = 0;
    return 1;
}

// With rl held and on().
static void mark(VkLatencyMarkerNV m, uint64_t id) {
    VkSetLatencyMarkerInfoNV i = {.sType = VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV, .presentID = id, .marker = m};
    R.marker(device_now(), R.swapchain, &i);
}

// With rl held: the open period's line, then the period's counters start from nothing (the highest id counted stays,
// so a frame is never counted twice across periods). The sleep counters go even with no period open, so they never
// carry frames from before the report was on into its first line.
static void report_close(void) {
    uint64_t sleeps = R.p_sleeps, slept = R.p_slept_ns, cut = R.p_cut;
    R.p_sleeps = R.p_slept_ns = R.p_cut = 0;
    if (!R.period_ns) return;
    char line[640];
    double secs = (double)(kern_now_ns() - R.period_ns) / 1e9;
    reflex_acc_line(&R.acc, R.period_mode, secs, sleeps, slept, cut, line, sizeof line);
    rt_log("%s", line);
    if (R.acc.dropped)
        rt_log("vk: NVIDIA Reflex: %u of the period's frames were left out of the averages (the period keeps %d)",
               R.acc.dropped, REPORT_CAP);
    uint64_t last = R.acc.last_id;
    memset(&R.acc, 0, sizeof R.acc);
    R.acc.last_id = last;
    R.period_ns = 0;
}

// With rl held: the markers stopped or the report was turned off. The open period ends with its line (once: a closed
// period has nothing to print), and the next read starts from the driver's frames of then, not from the ids that
// passed unread meanwhile (those are not "missed": nothing was reading).
static void report_stop(void) {
    report_close();
    R.reading = 0;
    R.query_frames = 0;
}

// With rl held and on(), on the present thread right after a game frame's present (vk_reflex_presented, called from
// vk_present.c flip_locked with the present lock held): with the report on, every REPORT_QUERY_FRAMES presents the
// driver's last frames go into the period, and a period of REPORT_PERIOD_NS or more is closed. Assumption: the
// swapchain is externally synchronised against vkAcquireNextImageKHR and vkQueuePresentKHR (the validation layer's
// threading check reports it otherwise), so the read runs where the present thread owns the swapchain, never on the
// game's thread. The lock order is the present lock, then rl; vk_reflex.c takes no other lock while holding rl.
static void report_tick(void) {
    if (!report_on()) {
        report_stop();
        return;
    }
    if (++R.query_frames < REPORT_QUERY_FRAMES) return;
    R.query_frames = 0;
    VkLatencyTimingsFrameReportNV rep[REPORT_WINDOW];
    VkDevice dev = device_now();
    VkGetLatencyMarkerInfoNV gi = {.sType = VK_STRUCTURE_TYPE_GET_LATENCY_MARKER_INFO_NV};
    R.timings(dev, R.swapchain, &gi);   // the count first
    uint32_t n = gi.timingCount < REPORT_WINDOW ? gi.timingCount : REPORT_WINDOW;
    uint64_t now = kern_now_ns();
    if (!R.period_ns) R.period_ns = now, R.period_mode = wanted_mode();
    if (n) {
        for (uint32_t i = 0; i < n; i++)
            rep[i] = (VkLatencyTimingsFrameReportNV){.sType = VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV};
        gi.timingCount = n, gi.pTimings = rep;
        R.timings(dev, R.swapchain, &gi);
        uint32_t got = gi.timingCount < n ? gi.timingCount : n;
        if (!R.reading) {   // the first read since the markers began: frames before its oldest id were not missed
            uint64_t low = 0;
            for (uint32_t i = 0; i < got; i++)
                if (rep[i].presentID && (!low || rep[i].presentID < low)) low = rep[i].presentID;
            if (low > R.acc.last_id + 1) R.acc.last_id = low - 1;
        }
        reflex_acc_add(&R.acc, rep, got);
    }
    R.reading = 1;
    if (now - R.period_ns >= REPORT_PERIOD_NS) report_close();
}

// With rl held and on(): the setting's sleep mode on the swapchain, when it changed.
static void apply_mode(void) {
    int want = wanted_mode();
    if (R.period_ns && R.period_mode != want) report_close();   // a period names one mode: the old one's ends here
    if (want == R.mode) return;
    VkLatencySleepModeInfoNV m = {.sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
                                  .lowLatencyMode = want >= 1, .lowLatencyBoost = want == 2, .minimumIntervalUs = 0};
    VkResult r = R.set_mode(device_now(), R.swapchain, &m);
    // want == 0 here means the markers flow for the report alone (on() holds only while marking())
    rt_log("vk: NVIDIA Reflex: %s%s", want == 0 ? "off (report only)" : want == 1 ? "on" : "on + boost",
           r == VK_SUCCESS ? "" : " (the driver refused the sleep mode)");
    R.mode = want;
}

int vk_reflex_available(void) {
    plat_mutex_lock(&rl);
    int r = ready();
    plat_mutex_unlock(&rl);
    return r;
}

void vk_reflex_swapchain_info(VkSwapchainCreateInfoKHR *ci) {
    plat_mutex_lock(&rl);
    R.latency_next = ready() && marking();
    if (R.latency_next) {   // Off: the swapchain as without Reflex
        R.latency_info = (VkSwapchainLatencyCreateInfoNV){.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV,
                                                          .pNext = ci->pNext, .latencyModeEnable = VK_TRUE};
        ci->pNext = &R.latency_info;
    }
    plat_mutex_unlock(&rl);
}

int vk_reflex_swapchain_stale(void) {
    plat_mutex_lock(&rl);
    int s = R.ready && R.swapchain && R.latency != marking();
    plat_mutex_unlock(&rl);
    return s;
}

void vk_reflex_swapchain_created(VkSwapchainKHR sc) {
    plat_mutex_lock(&rl);
    if (R.ready) {
        int was = R.latency;
        R.generation++;
        R.swapchain = sc, R.mode = -1, R.frame_marked = 0, R.unsent = 0, R.latency = R.latency_next;
        if (R.latency) apply_mode();
        else if (was) rt_log("vk: NVIDIA Reflex: off");
    }
    plat_mutex_unlock(&rl);
}

void vk_reflex_swapchain_destroyed(void) {
    plat_mutex_lock(&rl);
    R.generation++;
    R.swapchain = VK_NULL_HANDLE, R.latency = 0, R.frame_marked = 0, R.mode = -1;
    plat_mutex_unlock(&rl);
}

uint64_t vk_reflex_present_begins(void) {
    uint64_t id = 0;
    plat_mutex_lock(&rl);
    if (on() && R.frame_marked) {
        id = R.id;
        mark(VK_LATENCY_MARKER_SIMULATION_END_NV, id);
        mark(VK_LATENCY_MARKER_RENDERSUBMIT_START_NV, id);
    }
    plat_mutex_unlock(&rl);
    return id;
}

void vk_reflex_submit_ends(uint64_t id) {
    if (!id) return;
    plat_mutex_lock(&rl);
    if (on()) mark(VK_LATENCY_MARKER_RENDERSUBMIT_END_NV, id);
    plat_mutex_unlock(&rl);
}

const void *vk_reflex_present_id(const void *next, uint64_t id) {
    const void *r = next;
    plat_mutex_lock(&rl);
    if (id && on() && id > R.last_presented) {
        mark(VK_LATENCY_MARKER_PRESENT_START_NV, id);
        R.last_presented = id;
        R.pid_value = id;   // a copy: the game thread moves R.id on while the present reads this
        R.pid = (VkPresentIdKHR){.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR, .pNext = next, .swapchainCount = 1,
                                 .pPresentIds = &R.pid_value};
        r = &R.pid;
    }
    plat_mutex_unlock(&rl);
    return r;
}

void vk_reflex_presented(uint64_t id) {
    plat_mutex_lock(&rl);
    R.unsent = 0;
    if (id && on()) {
        mark(VK_LATENCY_MARKER_PRESENT_END_NV, id);
        report_tick();
    }
    plat_mutex_unlock(&rl);
}

void vk_reflex_sleep(void) {
    uint64_t generation, value;
    VkDevice dev = device_now();
    VkSemaphore wake;
    plat_mutex_lock(&rl);
    if (!on()) {
        report_stop();   // the markers stopped (or never ran): the open period's line, once
        plat_mutex_unlock(&rl);
        return;
    }
    generation = R.generation;
    apply_mode();   // the setting may have changed
    if (R.frame_marked) R.id++;   // the frame is over: the next one gets a new id
    int pace = wanted_mode() > 0;   // report only: the markers, and no sleep
    // The present thread flips a frame later than the game sleeps after it, so one sleep without a flip is normal; two
    // in a row mean nothing goes out (a minimised window): nothing to pace, and no 100 ms wait for it. A report-only
    // frame has no wait to skip and keeps its markers; its count stops at 2 so that it cannot wrap.
    if (pace && R.unsent >= 2) {
        R.skipped++;
        plat_mutex_unlock(&rl);
        return;
    }
    if (R.unsent < 2) R.unsent++;
    R.frame_marked = 0;
    if (!pace) {   // assumption: the markers alone do not pace the game, so the report sees it unpaced
        mark(VK_LATENCY_MARKER_SIMULATION_START_NV, R.id);
        mark(VK_LATENCY_MARKER_INPUT_SAMPLE_NV, R.id);
        R.frame_marked = 1;
        if (!report_on()) report_stop();   // the report was turned off (the read itself is on the present thread)
        plat_mutex_unlock(&rl);
        return;
    }
    if (++R.slept % 1800 == 0)
        rt_log("vk: NVIDIA Reflex: %llu sleeps run, %llu skipped", (unsigned long long)R.slept, (unsigned long long)R.skipped);
    wake = R.wake;
    VkLatencySleepInfoNV s = {.sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV, .signalSemaphore = wake,
                              .value = ++R.wake_value};
    value = s.value;
    VkResult r = R.sleep(dev, R.swapchain, &s);
    if (r == VK_SUCCESS) R.waiters++;
    plat_mutex_unlock(&rl);
    if (r != VK_SUCCESS) return;
    // The wait is outside the lock, so the present thread's markers are not held up for its length. 100 ms at most: a
    // driver that never wakes it does not stop the game.
    VkSemaphoreWaitInfo w = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1, .pSemaphores = &wake,
                             .pValues = &value};
    uint64_t t0 = kern_now_ns();
    VkResult wr = vkWaitSemaphores(dev, &w, 100000000ull);
    uint64_t waited = kern_now_ns() - t0;
    plat_mutex_lock(&rl);
    R.waiters--;
    R.p_sleeps++, R.p_slept_ns += waited, R.p_cut += wr == VK_TIMEOUT;   // a wait that ran out its cap: cut short
    if (!on()) {
        report_stop();
    } else if (generation == R.generation && value == R.wake_value) {
        mark(VK_LATENCY_MARKER_SIMULATION_START_NV, R.id);
        mark(VK_LATENCY_MARKER_INPUT_SAMPLE_NV, R.id);
        R.frame_marked = 1;
        if (!report_on()) report_stop();
    }
    plat_mutex_unlock(&rl);
}

// A device made: the state of the one before is dropped, so the extension and its feature are found anew (ready).
void vk_reflex_device_created(void) {
    plat_mutex_lock(&rl);
    memset(&R, 0, sizeof R);
    plat_mutex_unlock(&rl);
}

// Before the device goes (vk_device.c destroy_all, after the present side is released): the semaphore belongs to that
// device. Off from here (tried stays set, so nothing makes a semaphore on the dying device), and the semaphore goes
// once no thread waits on it: a wait is bounded to 100 ms.
void vk_reflex_release(void) {
    plat_mutex_lock(&rl);
    report_stop();   // the open period's line, while the device still answers
    VkDevice dev = device_now();
    R.ready = 0, R.tried = 1;
    int n = 0;
    while (R.waiters && n++ < 200) {
        plat_mutex_unlock(&rl);
        plat_sleep_ms(1);
        plat_mutex_lock(&rl);
    }
    if (R.wake && dev && !R.waiters) vkDestroySemaphore(dev, R.wake, NULL);
    R.wake = VK_NULL_HANDLE;
    plat_mutex_unlock(&rl);
}

#else   // Vulkan headers older than VK_NV_low_latency2: never available

int vk_reflex_available(void) { return 0; }
void vk_reflex_swapchain_info(VkSwapchainCreateInfoKHR *ci) { (void)ci; }
int vk_reflex_swapchain_stale(void) { return 0; }
void vk_reflex_swapchain_created(VkSwapchainKHR sc) { (void)sc; }
void vk_reflex_swapchain_destroyed(void) {}
uint64_t vk_reflex_present_begins(void) { return 0; }
void vk_reflex_submit_ends(uint64_t id) { (void)id; }
const void *vk_reflex_present_id(const void *next, uint64_t id) { (void)id; return next; }
void vk_reflex_presented(uint64_t id) { (void)id; }
void vk_reflex_sleep(void) {}
void vk_reflex_device_created(void) {}
void vk_reflex_release(void) {}

#endif
