// SPDX-License-Identifier: GPL-3.0-or-later
// NVIDIA Reflex through VK_NV_low_latency2, without NVIDIA's SDK (DKB_REFLEX = 1, or 2 for Reflex with Boost; off by
// default, experimental): the driver holds the start of the game's next frame back until the GPU is about to need it,
// so the frame's input is read later and its work waits less in the queue, for less delay from input to the screen.
// It is the Vulkan path of NVIDIA's low-latency mode, the one Vulkan games and DXVK-NVAPI use on Windows and Linux.
//
// The device enables VK_NV_low_latency2 and VK_KHR_present_id wherever it has both (vk_device.c), and the swapchain is
// made with latency mode allowed (vk_present.c build_swapchain), so the setting needs no restart: allowed alone it
// does nothing. While the setting is on:
// - after the game presented a frame (vk_backend.c vk_be_present, with Anti-Lag 2's input stage) that frame gets its
//   SIMULATION_END and RENDERSUBMIT_START markers, then vkLatencySleepNV signals a timeline semaphore when the next
//   frame should start; the game's thread waits for it there (at most SLEEP_MAX_NS) and gives the new frame its
//   SIMULATION_START and INPUT_SAMPLE markers;
// - on the present thread, right before the game's own frame is presented (where Anti-Lag 2 gives its present stage),
//   RENDERSUBMIT_END and PRESENT_START; the present carries the frame's index as its present id (VkPresentIdKHR,
//   vk_present.c flip_locked), and PRESENT_END follows it. Made frames (frame generation) carry no id and no marker.
// Off tells the driver once (vkSetLatencySleepModeNV with lowLatencyMode false); nothing else is called then.
//
// The game's frame here is the emulated game's frame: its simulation and its draws' recording run on the game's
// thread between two presents, so SIMULATION covers both, and RENDERSUBMIT is the step from the game's present to the
// present thread's blit. The driver only needs the markers in order and on the right present ids to measure the frame.
//
// Each present job keeps the game frame it was queued at. Anti-Lag 2 (vk_antilag.c) already carries one index through
// the present paths, so the two share it: vk_latency_frame packs Anti-Lag's index in the low 32 bits and Reflex's in
// the high 32, and vk_latency_present hands each its own.
//
// Locks: the swapchain belongs to the present lock (vk_present_lock), which is always taken before this file's rm.
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "platform/platform.h"

#ifdef VK_NV_low_latency2

#define SLEEP_MAX_NS 50000000ull   // a sleep the driver never ends (a swapchain gone meanwhile) gives up after 50 ms

static struct {
    int tried, ready;
    PFN_vkSetLatencySleepModeNV sleep_mode;
    PFN_vkLatencySleepNV sleep;
    PFN_vkSetLatencyMarkerNV marker;
    VkSemaphore sem;        // timeline semaphore the driver signals when the next frame should start
    uint64_t sem_value;
    int waiting;            // threads in the sleep's wait: the release leaves the semaphore to them
    int mode;               // the mode last given to the driver: 0 off, 1 on, 2 on with Boost
    uint64_t applied_gen;   // the swapchain generation it was given for (vk_present_latency_swapchain), 0 none
    uint64_t frame;         // the index of the game frame being made now: the present id of its present
    uint64_t since;         // the last index before the setting last changed: frames up to it get no markers
    uint64_t last_present;  // the last present id given: present ids must grow
    uint64_t sleeps, slept_ns, timeouts, presents;
} R;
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

// With the present lock and rm held: the setting given to the driver for the swapchain of now (again for a new
// swapchain); the swapchain while Reflex is on, VK_NULL_HANDLE otherwise.
static VkSwapchainKHR on(void) {
    if (!ready()) return VK_NULL_HANDLE;
    uint64_t gen = 0;
    VkSwapchainKHR sc = vk_present_latency_swapchain(&gen);
    if (!sc) return VK_NULL_HANDLE;
    int m = wanted();
    if (m != R.mode || gen != R.applied_gen) {
        VkLatencySleepModeInfoNV mi = {.sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
                                       .lowLatencyMode = m > 0, .lowLatencyBoost = m > 1,
                                       .minimumIntervalUs = 0};   // no limit of its own: the game's frame rate limit paces
        VkResult r = R.sleep_mode(vk_ctx()->device, sc, &mi);
        if (r != VK_SUCCESS) {
            rt_log("vk: NVIDIA Reflex: vkSetLatencySleepModeNV failed (%d): off", (int)r);
            m = 0;
        }
        if (m != R.mode) {
            rt_log("vk: NVIDIA Reflex: %s", m == 2 ? "on, with Boost" : m ? "on" : "off");
            R.since = R.frame;
        }
        R.mode = m, R.applied_gen = gen;
    }
    return R.mode ? sc : VK_NULL_HANDLE;
}

static void mark(VkSwapchainKHR sc, uint64_t id, VkLatencyMarkerNV m) {
    VkSetLatencyMarkerInfoNV mi = {.sType = VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV, .presentID = id, .marker = m};
    R.marker(vk_ctx()->device, sc, &mi);
}

int vk_reflex_available(void) {
    plat_mutex_lock(&rm);
    int r = ready();
    plat_mutex_unlock(&rm);
    return r;
}

uint64_t vk_reflex_frame(void) {
    plat_mutex_lock(&rm);
    uint64_t f = R.mode && R.frame > R.since ? R.frame : 0;
    plat_mutex_unlock(&rm);
    return f;
}

void vk_reflex_input(void) {
    VkDevice dev = VK_NULL_HANDLE;
    VkSemaphore sem = VK_NULL_HANDLE;
    uint64_t value = 0, frame = 0;
    vk_present_lock();
    plat_mutex_lock(&rm);
    VkSwapchainKHR sc = on();
    if (sc) {
        if (R.frame > R.since) {   // the frame just presented by the game
            mark(sc, R.frame, VK_LATENCY_MARKER_SIMULATION_END_NV);
            mark(sc, R.frame, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
        }
        frame = ++R.frame;
        VkLatencySleepInfoNV si = {.sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV, .signalSemaphore = R.sem,
                                   .value = R.sem_value + 1};
        if (R.sleep(vk_ctx()->device, sc, &si) == VK_SUCCESS) {
            value = ++R.sem_value, sem = R.sem, dev = vk_ctx()->device;
            R.waiting++;
        }
    }
    plat_mutex_unlock(&rm);
    vk_present_unlock();
    if (!frame) return;
    // The driver's sleep: outside both locks, so the present thread is not held up for its length.
    if (sem) {
        uint64_t t0 = kern_now_ns();
        VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                                  .pSemaphores = &sem, .pValues = &value};
        VkResult r = vkWaitSemaphores(dev, &wi, SLEEP_MAX_NS);
        uint64_t dt = kern_now_ns() - t0;
        plat_mutex_lock(&rm);
        R.waiting--;
        R.sleeps++, R.slept_ns += dt, R.timeouts += r == VK_TIMEOUT;
        if (R.sleeps % 1800 == 0)
            rt_log("vk: NVIDIA Reflex: %llu frames, slept %.2f ms a frame on average, %llu sleeps cut short, %llu "
                   "presents with markers", (unsigned long long)R.sleeps, R.slept_ns / 1e6 / (double)R.sleeps,
                   (unsigned long long)R.timeouts, (unsigned long long)R.presents);
        plat_mutex_unlock(&rm);
    }
    vk_present_lock();
    plat_mutex_lock(&rm);
    sc = on();
    if (sc && frame > R.since) {
        mark(sc, frame, VK_LATENCY_MARKER_SIMULATION_START_NV);
        mark(sc, frame, VK_LATENCY_MARKER_INPUT_SAMPLE_NV);
    }
    plat_mutex_unlock(&rm);
    vk_present_unlock();
}

void vk_reflex_present(uint64_t frame) {
    if (!frame) return;   // a made frame, or a frame queued while Reflex was off
    vk_present_lock();
    plat_mutex_lock(&rm);
    VkSwapchainKHR sc = on();
    // a frame from before the setting was last turned on had its markers in the driver's earlier run
    if (sc && frame > R.since && frame > R.last_present) {
        mark(sc, frame, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
        mark(sc, frame, VK_LATENCY_MARKER_PRESENT_START_NV);
        R.last_present = frame;
        vk_present_next_id(frame);   // the next present carries it (vk_present.c flip_locked)
    }
    plat_mutex_unlock(&rm);
    vk_present_unlock();
}

void vk_reflex_presented(uint64_t id) {
    plat_mutex_lock(&rm);
    uint64_t gen = 0;
    VkSwapchainKHR sc = R.ready && R.mode ? vk_present_latency_swapchain(&gen) : VK_NULL_HANDLE;
    if (sc && gen == R.applied_gen) {
        mark(sc, id, VK_LATENCY_MARKER_PRESENT_END_NV);
        R.presents++;
    }
    plat_mutex_unlock(&rm);
}

// Before the device goes (vk_device.c vk_shutdown): the functions, the semaphore and the state belong to that device.
void vk_reflex_release(void) {
    plat_mutex_lock(&rm);
    VkCtx *c = vk_ctx();
    if (R.sem && c && c->device && !R.waiting) vkDestroySemaphore(c->device, R.sem, NULL);
    memset(&R, 0, sizeof R);
    plat_mutex_unlock(&rm);
}

#else   // Vulkan headers older than VK_NV_low_latency2: never available

int vk_reflex_available(void) { return 0; }
uint64_t vk_reflex_frame(void) { return 0; }
void vk_reflex_input(void) {}
void vk_reflex_present(uint64_t frame) { (void)frame; }
void vk_reflex_presented(uint64_t id) { (void)id; }
void vk_reflex_release(void) {}

#endif

// The one index each present job keeps for both low-latency modes: Anti-Lag 2's in the low 32 bits, Reflex's in the
// high 32 (a frame counter would take years at 360 fps to pass 32 bits).
uint64_t vk_latency_frame(void) { return (vk_antilag_frame() & 0xffffffffull) | vk_reflex_frame() << 32; }
void vk_latency_input(void) {
    vk_antilag_input();
    vk_reflex_input();
}
void vk_latency_present(uint64_t tag) {
    vk_antilag_present(tag & 0xffffffffull);
    vk_reflex_present(tag >> 32);
}
