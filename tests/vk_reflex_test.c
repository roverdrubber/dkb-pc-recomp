// Exercise the real vk_reflex.c (NVIDIA Reflex through VK_NV_low_latency2) against a fake driver and a fake present
// path, without a GPU, a window or game files. The program reads one command per line from stdin (the script of a case
// in tests/vk_reflex_test.py) and prints the calls the driver stand-in received, one line each, so that the Python side
// compares the whole call sequence with the one it expects.
//
// Commands (numbers are decimal):
//   reflex N | report N        DKB_REFLEX and DKB_REFLEX_REPORT as cfg_int returns them
//   gen N                      the swapchain generation (0: headless, no latency swapchain), its handle is 100 + N
//   antilag V                  what the vk_antilag_frame stand-in returns
//   wait T|S                   vkWaitSemaphores returns VK_TIMEOUT / VK_SUCCESS
//   setmode_fail 0|1           vkSetLatencySleepModeNV fails
//   release_in_wait 0|1        the next wait calls vk_reflex_release (a release during the sleep)
//   input                      vk_latency_input
//   tag                        prints "tag <vk_latency_frame()>"
//   flip TAG                   what vk_present.c flip_locked does for a queued flip: present stage, the present,
//                              present end (the stages only for a nonzero tag)
//   present TAG | presented TAG   the two halves of flip alone
//   release                    vk_reflex_release
//   oinput | oflip AL          the calls Anti-Lag 2 got on bananza before this change (the oracle of case A2)
//   setreflex FRAME SINCE FLOW sets the Reflex frame state directly (case A3)
//   flow 0|1                   whether markers flow (what the last input stage found), for the submission ids
//   submit F                   prints "id <vk_reflex_submit_id(F)>": a submission of Reflex frame F, in queue order
//   waitns N                   the sleep's wait takes N ns of kern_now_ns time; advance N: the clock moves N ns
//   setwin N + N lines         the next vkGetLatencyTimingsNV returns these N reports; a line is
//                              "id input simStart simEnd driverStart gpuStart gpuEnd" (microseconds)
//   acc_reset | accwin N + N lines | accline MODE SECONDS SLEEPS SLEPT_NS CUT
//                              the accumulator alone: reset, add one window, print its line and counters
//   stats                      prints the sleep counters and the state
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "platform/platform.h"
#include "vk_reflex.c"

#define HANDLE(type, value) ((type)(uintptr_t)(value))
static VkCtx ctx;
static int g_reflex, g_report;
static uint64_t g_gen, g_antilag, g_now;
static VkResult g_wait_result = VK_SUCCESS;
static int g_setmode_fail, g_release_in_wait;
static int g_present_depth;
// Present-lock takes, and those made inside `input` (the game thread's step): the default path must take none, since
// the present thread holds that lock across a present that can block on the display (vk_present.c flip_locked).
static long g_present_locks, g_input_locks;
static uint64_t g_wait_ns;
static VkLatencyTimingsFrameReportNV g_win[256];
static uint32_t g_win_n;

static void out(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void out(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
}

VkCtx *vk_ctx(void) { return &ctx; }
int cfg_int(const char *name) {
    if (!strcmp(name, "DKB_REFLEX")) return g_reflex;
    if (!strcmp(name, "DKB_REFLEX_REPORT")) return g_report;
    abort();   // reflex reads nothing else
}
// The report line goes to stdout for the cases that compare it; every other log line to stderr.
void rt_log(const char *fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    if (strstr(msg, " frames reported")) out("report %s", msg);
    else fprintf(stderr, "[log] %s\n", msg);
}
uint64_t kern_now_ns(void) { return g_now += 1000; }

// The locks: not recursive for rm (a self-deadlock aborts), recursive for the present lock, and the order the file
// documents (the present lock before rm) is checked when the present lock is taken.
void plat_mutex_lock(PlatMutex *m) { assert(!m->p); m->p = (void *)1; }
void plat_mutex_unlock(PlatMutex *m) { assert(m->p); m->p = NULL; }
void vk_present_lock(void) { assert(!rm.p); g_present_depth++, g_present_locks++; }
void vk_present_unlock(void) { assert(g_present_depth > 0); g_present_depth--; }
VkSwapchainKHR vk_present_latency_swapchain(uint64_t *gen) {
    assert(g_present_depth > 0);   // the swapchain belongs to the present lock
    *gen = g_gen;
    return g_gen ? HANDLE(VkSwapchainKHR, 100 + g_gen) : VK_NULL_HANDLE;
}

// Anti-Lag 2 stand-ins: what it received, and the index it hands out.
uint64_t vk_antilag_frame(void) { return g_antilag; }
void vk_antilag_input(void) { out("al_input"); }
void vk_antilag_present(uint64_t frame) { out("al_present %llu", (unsigned long long)frame); }

static const char *const marker_names[] = {"SIMULATION_START", "SIMULATION_END", "RENDERSUBMIT_START",
                                           "RENDERSUBMIT_END", "PRESENT_START", "PRESENT_END", "INPUT_SAMPLE"};
static VkResult VKAPI_CALL fake_set_mode(VkDevice dev, VkSwapchainKHR sc, const VkLatencySleepModeInfoNV *mi) {
    (void)dev;
    assert(mi->sType == VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV && mi->minimumIntervalUs == 0);
    out("setmode low=%u boost=%u sc=%llu", mi->lowLatencyMode, mi->lowLatencyBoost, (unsigned long long)(uintptr_t)sc);
    return g_setmode_fail ? VK_ERROR_INITIALIZATION_FAILED : VK_SUCCESS;
}
static VkResult VKAPI_CALL fake_sleep(VkDevice dev, VkSwapchainKHR sc, const VkLatencySleepInfoNV *si) {
    (void)dev;
    assert(si->signalSemaphore && si->value >= 1);
    out("sleep sc=%llu", (unsigned long long)(uintptr_t)sc);
    return VK_SUCCESS;
}
static void VKAPI_CALL fake_marker(VkDevice dev, VkSwapchainKHR sc, const VkSetLatencyMarkerInfoNV *mi) {
    (void)dev;
    assert(mi->marker < sizeof marker_names / sizeof *marker_names);
    out("marker %s %llu sc=%llu", marker_names[mi->marker == VK_LATENCY_MARKER_INPUT_SAMPLE_NV ? 6 : mi->marker],
        (unsigned long long)mi->presentID, (unsigned long long)(uintptr_t)sc);
}

static void VKAPI_CALL fake_timings(VkDevice dev, VkSwapchainKHR sc, VkGetLatencyMarkerInfoNV *gi) {
    (void)dev; (void)sc;
    assert(gi->sType == VK_STRUCTURE_TYPE_GET_LATENCY_MARKER_INFO_NV);
    if (!gi->pTimings) {
        out("timings count");
        gi->timingCount = g_win_n;
        return;
    }
    out("timings fill %u", gi->timingCount);
    assert(gi->timingCount <= g_win_n);
    for (uint32_t i = 0; i < gi->timingCount; i++) {
        assert(gi->pTimings[i].sType == VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV);
        VkLatencyTimingsFrameReportNV r = g_win[i];
        r.sType = gi->pTimings[i].sType;
        gi->pTimings[i] = r;
    }
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice dev, const char *name) {
    assert(dev == ctx.device);
    out("proc %s", name);
    if (!strcmp(name, "vkSetLatencySleepModeNV")) return (PFN_vkVoidFunction)fake_set_mode;
    if (!strcmp(name, "vkLatencySleepNV")) return (PFN_vkVoidFunction)fake_sleep;
    if (!strcmp(name, "vkSetLatencyMarkerNV")) return (PFN_vkVoidFunction)fake_marker;
    if (!strcmp(name, "vkGetLatencyTimingsNV")) return (PFN_vkVoidFunction)fake_timings;
    return NULL;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(VkDevice dev, const VkSemaphoreCreateInfo *ci,
                                                const VkAllocationCallbacks *alloc, VkSemaphore *sem) {
    (void)dev; (void)alloc;
    const VkSemaphoreTypeCreateInfo *ti = ci->pNext;
    assert(ti && ti->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE);
    out("create_semaphore");
    *sem = HANDLE(VkSemaphore, 7);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroySemaphore(VkDevice dev, VkSemaphore sem, const VkAllocationCallbacks *alloc) {
    (void)dev; (void)sem; (void)alloc;
    out("destroy_semaphore");
}
VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphores(VkDevice dev, const VkSemaphoreWaitInfo *wi, uint64_t timeout) {
    (void)dev;
    assert(wi->semaphoreCount == 1 && wi->pSemaphores[0] && wi->pValues[0] >= 1);
    assert(!rm.p && g_present_depth == 0);   // the sleep waits outside both locks
    out("wait ns=%llu", (unsigned long long)timeout);
    g_now += g_wait_ns;
    if (g_release_in_wait) {
        g_release_in_wait = 0;
        vk_reflex_release();
    }
    return g_wait_result;
}

static void do_present(uint64_t tag) {
    vk_present_lock();
    if (tag) vk_latency_present(tag);
    vk_present_unlock();
}
static void do_presented(uint64_t tag) {
    vk_present_lock();
    if (tag) vk_latency_presented(tag);
    vk_present_unlock();
}

static ReflexAcc t_acc;
static void read_reports(uint32_t n, VkLatencyTimingsFrameReportNV *out_reports) {
    char line[256];
    for (uint32_t i = 0; i < n; i++) {
        unsigned long long v[7] = {0};
        if (!fgets(line, sizeof line, stdin) ||
            sscanf(line, "%llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]) != 7)
            abort();
        out_reports[i] = (VkLatencyTimingsFrameReportNV){.sType = VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV,
            .presentID = v[0], .inputSampleTimeUs = v[1], .simStartTimeUs = v[2], .simEndTimeUs = v[3],
            .driverStartTimeUs = v[4], .gpuRenderStartTimeUs = v[5], .gpuRenderEndTimeUs = v[6]};
    }
}

int main(void) {
    ctx.device = HANDLE(VkDevice, 5);
    ctx.has_low_latency2 = 1;
    char line[256];
    while (fgets(line, sizeof line, stdin)) {
        char cmd[32] = "";
        unsigned long long a = 0, b = 0, c = 0;
        int n = sscanf(line, "%31s %llu %llu %llu", cmd, &a, &b, &c);
        if (n < 1) continue;
        if (!strcmp(cmd, "reflex")) g_reflex = (int)a;
        else if (!strcmp(cmd, "report")) g_report = (int)a;
        else if (!strcmp(cmd, "gen")) g_gen = a;
        else if (!strcmp(cmd, "antilag")) g_antilag = a;
        else if (!strcmp(cmd, "wait")) g_wait_result = line[5] == 'T' ? VK_TIMEOUT : VK_SUCCESS;
        else if (!strcmp(cmd, "setmode_fail")) g_setmode_fail = (int)a;
        else if (!strcmp(cmd, "release_in_wait")) g_release_in_wait = (int)a;
        else if (!strcmp(cmd, "input")) {
            long before = g_present_locks;
            vk_latency_input();
            g_input_locks += g_present_locks - before;
        } else if (!strcmp(cmd, "input_locks")) out("input_locks %ld", g_input_locks);
        else if (!strcmp(cmd, "tag")) out("tag %llu", (unsigned long long)vk_latency_frame());
        else if (!strcmp(cmd, "flip")) {
            do_present(a);
            out("queue_present");
            do_presented(a);
        } else if (!strcmp(cmd, "present")) do_present(a);
        else if (!strcmp(cmd, "presented")) do_presented(a);
        else if (!strcmp(cmd, "release")) vk_reflex_release();
        else if (!strcmp(cmd, "oinput")) vk_antilag_input();
        else if (!strcmp(cmd, "oflip")) {
            if (a) vk_antilag_present(a);
            out("queue_present");
        } else if (!strcmp(cmd, "setreflex")) R.frame = a, R.since = b, R.flow = (int)c;
        else if (!strcmp(cmd, "flow")) __atomic_store_n(&flow_flag, (int)a, __ATOMIC_RELAXED);
        else if (!strcmp(cmd, "submit")) out("id %llu", (unsigned long long)vk_reflex_submit_id(a));
        else if (!strcmp(cmd, "waitns")) g_wait_ns = a;
        else if (!strcmp(cmd, "advance")) g_now += a;
        else if (!strcmp(cmd, "setwin")) {
            assert(a <= 256);
            g_win_n = (uint32_t)a;
            read_reports(g_win_n, g_win);
        } else if (!strcmp(cmd, "acc_reset")) memset(&t_acc, 0, sizeof t_acc);
        else if (!strcmp(cmd, "accwin")) {
            VkLatencyTimingsFrameReportNV w[256];
            assert(a <= 256);
            read_reports((uint32_t)a, w);
            reflex_acc_add(&t_acc, w, (uint32_t)a);
        } else if (!strcmp(cmd, "accline")) {
            double secs;
            unsigned long long sleeps, slept, cut;
            int mode;
            if (sscanf(line, "%*s %d %lf %llu %llu %llu", &mode, &secs, &sleeps, &slept, &cut) != 5) abort();
            char buf[512];
            reflex_acc_line(&t_acc, mode, secs, sleeps, slept, cut, buf, sizeof buf);
            out("line %s", buf);
            out("acc n=%u incomplete=%u missed=%u dropped=%u last_id=%llu", t_acc.n, t_acc.incomplete, t_acc.missed,
                t_acc.dropped, (unsigned long long)t_acc.last_id);
        } else if (!strcmp(cmd, "stats"))
            out("stats sleeps=%llu timeouts=%llu waiting=%d tried=%d frame=%llu mode=%d", (unsigned long long)R.sleeps,
                (unsigned long long)R.timeouts, R.waiting, R.tried, (unsigned long long)R.frame, R.mode);
        else {
            fprintf(stderr, "unknown command: %s", line);
            return 2;
        }
    }
    return 0;
}
