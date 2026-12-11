// Exercise the real vk_reflex.c (NVIDIA Reflex through VK_NV_low_latency2) against a fake driver and a fake present
// path, without a GPU, a window or game files. The program reads one command per line from stdin (the script of a case
// in tests/vk_reflex_test.py) and prints the calls the driver stand-in received, one line each, so that the Python side
// compares the whole call sequence with the one it expects.
//
// Commands (numbers are decimal):
//   reflex N | report N        DKB_REFLEX and DKB_REFLEX_REPORT as cfg_int returns them
//   fg N                       what vk_fg_mode returns
//   gen N                      a swapchain is made, handle 100 + N: prints "swapchain latency=0|1 sc=H" (whether the
//                              creation info got the latency info chained); gen 0: none is made (headless)
//   stale                      prints "stale 0|1" (vk_reflex_swapchain_stale)
//   wait T|S                   vkWaitSemaphores returns VK_TIMEOUT / VK_SUCCESS
//   setmode_fail 0|1           vkSetLatencySleepModeNV fails
//   frame                      one game frame the way vk_backend.c vk_be_present and vk_present.c flip_locked run it:
//                              vk_reflex_present_begins, the blit's submit end, the present's id and end marker, then
//                              vk_reflex_sleep. Prints "begins ID" first and "present id=ID" when the id was chained
//   nopresent                  like frame, but the present side never runs (a minimised window): only begins + sleep
//   release                    vk_reflex_release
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
static int g_reflex, g_report, g_fg;
static VkResult g_wait_result = VK_SUCCESS;
static int g_setmode_fail;

static void out(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void out(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
}

VkCtx *vk_ctx(void) { return &ctx; }
int vk_fg_mode(void) { return g_fg; }
int cfg_int(const char *name) {
    if (!strcmp(name, "DKB_REFLEX")) return g_reflex;
    if (!strcmp(name, "DKB_REFLEX_REPORT")) return g_report;
    abort();   // reflex reads nothing else
}
void rt_log(const char *fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    fprintf(stderr, "[log] %s\n", msg);
}
void plat_sleep_ms(uint32_t ms) { (void)ms; }

// The lock: not recursive (a self-deadlock aborts).
void plat_mutex_lock(PlatMutex *m) { assert(!m->p); m->p = (void *)1; }
void plat_mutex_unlock(PlatMutex *m) { assert(m->p); m->p = NULL; }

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

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice dev, const char *name) {
    assert(dev == ctx.device);
    out("proc %s", name);
    if (!strcmp(name, "vkSetLatencySleepModeNV")) return (PFN_vkVoidFunction)fake_set_mode;
    if (!strcmp(name, "vkLatencySleepNV")) return (PFN_vkVoidFunction)fake_sleep;
    if (!strcmp(name, "vkSetLatencyMarkerNV")) return (PFN_vkVoidFunction)fake_marker;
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
    assert(!rl.p);   // the sleep waits outside the lock
    out("wait ns=%llu", (unsigned long long)timeout);
    return g_wait_result;
}

static void make_swapchain(uint64_t gen) {
    if (!gen) return;
    VkSwapchainCreateInfoKHR ci = {.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    vk_reflex_swapchain_destroyed();   // vk_present.c create_swapchain: the old one goes first
    vk_reflex_swapchain_info(&ci);
    const VkSwapchainLatencyCreateInfoNV *li = ci.pNext;
    int latency = li && li->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV && li->latencyModeEnable;
    assert(!ci.pNext || latency);
    VkSwapchainKHR sc = HANDLE(VkSwapchainKHR, 100 + gen);
    out("swapchain latency=%d sc=%llu", latency, (unsigned long long)(uintptr_t)sc);
    vk_reflex_swapchain_created(sc);
}

// One game frame, in the order of vk_be_present with the replay on the game thread: the present is queued and run
// (the present thread's steps), then the sleep.
static void game_frame(int presented) {
    uint64_t id = vk_reflex_present_begins();
    out("begins %llu", (unsigned long long)id);
    if (presented) {
        vk_reflex_submit_ends(id);
        const void *next = vk_reflex_present_id(NULL, id);
        uint64_t rid = 0;
        if (next) {
            const VkPresentIdKHR *p = next;
            assert(p->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR && p->swapchainCount == 1);
            rid = p->pPresentIds[0];
            out("present id=%llu", (unsigned long long)rid);
        }
        vk_reflex_presented(rid);
    }
    vk_reflex_sleep();
}

int main(void) {
    ctx.device = HANDLE(VkDevice, 5);
    ctx.has_low_latency2 = 1;
    char line[256];
    while (fgets(line, sizeof line, stdin)) {
        char cmd[32] = "";
        unsigned long long a = 0;
        int n = sscanf(line, "%31s %llu", cmd, &a);
        if (n < 1) continue;
        if (!strcmp(cmd, "reflex")) g_reflex = (int)a;
        else if (!strcmp(cmd, "report")) g_report = (int)a;
        else if (!strcmp(cmd, "fg")) g_fg = (int)a;
        else if (!strcmp(cmd, "gen")) make_swapchain(a);
        else if (!strcmp(cmd, "stale")) out("stale %d", vk_reflex_swapchain_stale());
        else if (!strcmp(cmd, "wait")) g_wait_result = line[5] == 'T' ? VK_TIMEOUT : VK_SUCCESS;
        else if (!strcmp(cmd, "setmode_fail")) g_setmode_fail = (int)a;
        else if (!strcmp(cmd, "frame")) game_frame(1);
        else if (!strcmp(cmd, "nopresent")) game_frame(0);
        else if (!strcmp(cmd, "release")) vk_reflex_release();
        else if (!strcmp(cmd, "stats"))
            out("stats slept=%llu skipped=%llu waiters=%d tried=%d id=%llu mode=%d", (unsigned long long)R.slept,
                (unsigned long long)R.skipped, R.waiters, R.tried, (unsigned long long)R.id, R.mode);
        else {
            fprintf(stderr, "unknown command: %s", line);
            return 2;
        }
    }
    return 0;
}
