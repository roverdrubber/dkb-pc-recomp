// Submission, fences and the completion thread of the Vulkan back end.
// One timeline semaphore (VkCtx.timeline) orders everything: each submission records its command handles into a
// primary command buffer (vk_exec_record) and signals the next timeline value, which is the NVN fence value
// the front end hands to syncs. The completion thread waits on the timeline and, in submit order, runs the CPU side
// effects queued for each value (event writes, counter reports, sync state), then frees the memory and texture objects whose users
// completed. A value counts as done only after its side effects ran, so a guest woken by fence_wait sees them.
//
// The submission shape (one timeline value per submission, signalled at ALL_COMMANDS, vkWaitSemaphores for waits, a
// failed wait treated as a lost device) follows LAS Recomp runtime/nvn/vulkan/exec.c:39-110, 355-397
// (https://github.com/peiikai/LASRecomp @ da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai).
// Side effects written after GPU completion, as MacNativeGames does: games/totk/third_party/d2r_gfx/gfx/nvn/hle_nvn.c:7-9
// (https://github.com/ly05010419/MacNativeGames @ b75be8cfa704df3701e86130c8ced268e79d6b11, MIT, Copyright (c) 2026
// jhaizhou; origin d2r-mobile).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "vk_exec.h"
#include "platform/platform.h"

#define WEAK __attribute__((weak))

typedef struct { uint64_t fence; void (*fn)(void *); void *arg; } Pending;
typedef struct { VkCommandBuffer cb; uint64_t fence; } CmdSlot;   // reusable once the timeline reached fence

static PlatMutex start_lock = PLAT_MUTEX_INIT;
static int started;
static PlatThread *completion_thread;

// Submissions: one at a time, so timeline values are signalled in the order they are handed out.
static PlatMutex sub_lock = PLAT_MUTEX_INIT;
static VkCommandPool cmd_pool;
static CmdSlot *slots;
static int nslots;
static int cur_slot;          // the slot vk_sync_submit records into now (an index: take_slot may move slots)
static uint64_t cur_fence;    // the value of the submission being recorded

// Shared with the completion thread (st_lock).
static PlatMutex st_lock = PLAT_MUTEX_INIT;
static PlatCond cv_work = PLAT_COND_INIT;   // a submission, a callback or stop
static PlatCond cv_done = PLAT_COND_INIT;   // done advanced
static uint64_t issued, done;     // newest submitted value; newest value whose side effects ran
static uint64_t reserved;         // asynchronous replay: newest value handed out before its submission (>= issued)
static int stop;
static Pending *queue;            // side effects in the order they were added
static int qhead, qn, qcap;

// ---- GPU time (DKB_TRACE=perf): each submission part (vk_sync_split) writes a timestamp when it starts and when it
// ends, into a ring of query pairs. The completion thread reads a pair once the part's value is reached and adds the
// part's interval to the busy time, counting overlap with the previous part once. Off (one log line) when the queue
// family has no timestamp bits or the period is 0. Upload batches (vk_memory.c) are not timed.
#define TS_PAIRS 1024
static VkQueryPool ts_pool;
static int ts_state;                       // 0 not set up, 1 on, -1 off
static double ts_period;                   // ns per tick
static uint64_t ts_mask;                   // valid bits of a timestamp
static uint32_t ts_next;                   // submitting thread (sub_lock): next pair
static volatile uint8_t ts_busy[TS_PAIRS]; // written until the completion thread read the pair
static int ts_cur = -1;                    // the pair of the part being recorded, -1 untimed
static uint64_t ts_last_end;               // completion thread: end of the latest part read (ticks)
static volatile int64_t ts_busy_ns, ts_parts, ts_missed;
static volatile int ts_for_busy;           // DKB_GPU_TIMESTAMPS: every part is timed, also without perf timing
static uint64_t ts_busy_total;             // completion thread: GPU busy ns since the start, overlap counted once
static int ts_timing(void) { return perf_gpu_timing() || __atomic_load_n(&ts_for_busy, __ATOMIC_RELAXED); }

// On the first submission that wants timing (perf_gpu_timing: DKB_TRACE=perf or the full performance overlay).
static void ts_setup(VkCtx *c) {
    ts_state = -1;
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, NULL);
    VkQueueFamilyProperties *qp = calloc(nq ? nq : 1, sizeof *qp);
    if (!qp) return;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, qp);
    uint32_t bits = c->gfx_family < nq ? qp[c->gfx_family].timestampValidBits : 0;
    free(qp);
    float period = c->props.limits.timestampPeriod;
    if (!bits || period <= 0) {
        rt_log("vk: no GPU timestamps on this queue (valid bits %u, period %.3f ns): the perf line shows no GPU time", bits, period);
        return;
    }
    VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                .queryCount = 2 * TS_PAIRS};
    VkResult r = vkCreateQueryPool(c->device, &qi, NULL, &ts_pool);
    if (r != VK_SUCCESS) {
        rt_log("vk: timestamp query pool failed (%d): the perf line shows no GPU time", (int)r);
        return;
    }
    ts_period = period;
    ts_mask = bits >= 64 ? ~0ull : (1ull << bits) - 1;
    ts_state = 1;
}

// What the replay part being timed draws and dispatches (vk_sync_note), kept with its pair: a part that runs on the GPU
// for at least DKB_PERF_SLOW_GPU_MS (default 100) gets a line naming its work, at most 200 lines. A respawn in the
// Ingot Isle Cave-In section (#10) spent about 16.8 s of GPU time per frame inside the replay's parts.
#define NOTE_PAIRS 6
#define NOTE_ARGS 65536   // indirect argument addresses and storage writes kept per part
// size 0: an indirect draw's arguments at addr, drawn by stages a/b; else a storage write of [addr, addr+size) by
// stage a, in recording order with the draws.
typedef struct { uint64_t addr, a, b, size; } NoteArg;
typedef struct PassMark { uint32_t q; uint64_t key; } PassMark;   // DKB_PASS_GPU (vk_sync_mark)
typedef struct VkSyncNote {
    uint32_t draws, draws_ind, dispatches, dispatches_ind, pairs;
    uint64_t max_work, max_a, max_b;               // the largest direct draw (vertices x instances) or dispatch (groups)
    uint64_t a[NOTE_PAIRS], b[NOTE_PAIRS];         // the first distinct stage names: vertex/fragment, or compute/0
    uint64_t last_a, last_b;                       // the stages of the last noted draw or dispatch
    NoteArg *args;                                 // indirect draws whose arguments the host can read (malloc'd)
    uint32_t nargs, cap;
    struct PassMark *marks;                        // DKB_PASS_GPU: timestamps at the pass edges (malloc'd)
    uint32_t nmarks, mcap;
} PartNote;
static PartNote note;   // the part being recorded (sub_lock, like ts_cur)

// A slice of a sliced pass (vk_exec.c par_record) records on a worker while the replay thread records other parts, so it
// notes into a note of its own (vk_sync_slice_note_begin), NULL when the pass's part is untimed. The replay thread folds
// it into the part that executes the slice (vk_sync_note_merge). The replay thread records slices too: the switch is
// per thread.
static _Thread_local int note_in_slice;
static _Thread_local PartNote *note_slice;

// The part notes are the perf trace's: DKB_GPU_TIMESTAMPS times the parts without them.
static PartNote *note_cur(void) { return note_in_slice ? note_slice : ts_cur >= 0 && perf_gpu_timing() ? &note : NULL; }

int vk_sync_noting(void) { return note_cur() != NULL; }

static void note_push_to(PartNote *n, NoteArg e) {
    if (!n || n->nargs >= NOTE_ARGS) return;
    if (n->nargs == n->cap) {
        uint32_t cap = n->cap ? 2 * n->cap : 256;
        NoteArg *p = realloc(n->args, cap * sizeof *p);
        if (!p) return;
        n->args = p, n->cap = cap;
    }
    n->args[n->nargs++] = e;
}

void vk_sync_note_args(uint64_t addr) {
    PartNote *n = note_cur();
    if (n) note_push_to(n, (NoteArg){addr, n->last_a, n->last_b, 0});
}

void vk_sync_note_write(uint64_t addr, uint64_t size, uint64_t stage) {
    if (size) note_push_to(note_cur(), (NoteArg){addr, stage, 0, size});
}

static void note_pair(PartNote *n, uint64_t a, uint64_t b) {
    for (uint32_t i = 0; i < n->pairs; i++)
        if (n->a[i] == a && n->b[i] == b) return;
    if (n->pairs < NOTE_PAIRS) n->a[n->pairs] = a, n->b[n->pairs] = b, n->pairs++;
}

void vk_sync_note(int kind, uint64_t a, uint64_t b, uint64_t work) {
    PartNote *n = note_cur();
    if (!n) return;
    if (kind >= 2 && n == &note && n->nmarks) {   // DKB_PASS_GPU: a dispatch's mark takes its compute stage's name
        uint64_t *k = &n->marks[n->nmarks - 1].key;
        if (*k == (2 | 251 << 2)) *k = a << 10 | 252 << 2 | 2;   // vk_exec.c walk marks a dispatch with 251
    }
    n->last_a = a, n->last_b = b;
    if (kind == 0) n->draws++;
    else if (kind == 1) n->draws_ind++;
    else if (kind == 2) n->dispatches++;
    else n->dispatches_ind++;
    if (work > n->max_work) n->max_work = work, n->max_a = a, n->max_b = b;
    note_pair(n, a, b);
}

VkSyncNote *vk_sync_slice_note_begin(int on) {
    note_in_slice = 1;
    note_slice = on ? calloc(1, sizeof *note_slice) : NULL;   // out of memory: the slice goes unnoted
    return note_slice;
}

void vk_sync_slice_note_end(void) { note_in_slice = 0, note_slice = NULL; }

// Adds a slice's note to `to`, in slice order: the slices' secondaries run where the pass ends, after what the part
// noted before, so the storage writes stay ahead of the indirect draws that follow them.
static void note_fold(PartNote *to, const PartNote *n) {
    to->draws += n->draws, to->draws_ind += n->draws_ind;
    to->dispatches += n->dispatches, to->dispatches_ind += n->dispatches_ind;
    if (n->max_work > to->max_work) to->max_work = n->max_work, to->max_a = n->max_a, to->max_b = n->max_b;
    for (uint32_t i = 0; i < n->pairs; i++) note_pair(to, n->a[i], n->b[i]);
    for (uint32_t i = 0; i < n->nargs; i++) note_push_to(to, n->args[i]);
    if (n->draws + n->draws_ind + n->dispatches + n->dispatches_ind) to->last_a = n->last_a, to->last_b = n->last_b;
}

typedef struct { uint32_t pair, noted, prologue; uint64_t fence; PartNote note; } TsRead;

// DKB_PASS_GPU=1 with the perf trace: the replay thread writes a timestamp where each of its render passes begins
// (after the barrier before it) and ends (vk_sync_mark), and the GPU time between two marks of a part goes to the key
// of the first: the pass's targets (vk_exec.c vk_exec_pass_begin), or 0 for what runs outside passes (barriers,
// dispatches, copies, clears). Every 600 frames the perf trace lists the costliest keys. Marks of a part that the
// replay holds back (vk_sync_split_defer) may land in the next part's list; their time then goes to the wrong key.
// The ring's size. Metal keeps a counter sample buffer to 32768 bytes, so on MoltenVK a larger pool makes it emulate
// the timestamps on the CPU; 4096 queries still span several frames of passes.
static uint32_t mk_q;
static VkQueryPool mk_pool;
static uint32_t mk_next;
static int mk_on = -1;
#define MK_KEYS 4096
static struct { uint64_t key, ns, n; } mk_sum[MK_KEYS];   // completion thread
static uint64_t mk_frames;

void vk_sync_mark(VkCommandBuffer cb, uint64_t key) {
    if (note_in_slice || ts_cur < 0) return;
    if (mk_on < 0) {
        mk_on = rt_knob("PASS_GPU", "0");
        mk_q = vk_caps.moltenvk ? 4096 : 65536;
        VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                    .queryCount = mk_q};
        if (mk_on && vkCreateQueryPool(vk_ctx()->device, &qi, NULL, &mk_pool) != VK_SUCCESS) mk_on = 0;
    }
    if (!mk_on) return;
    if (note.nmarks == note.mcap) {
        uint32_t cap = note.mcap ? 2 * note.mcap : 64;
        PassMark *p = realloc(note.marks, cap * sizeof *p);
        if (!p) return;
        note.marks = p, note.mcap = cap;
    }
    uint32_t q = mk_next++ % mk_q;   // ponytail: a ring read within a few frames, no busy check
    vkCmdResetQueryPool(cb, mk_pool, q, 1);
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mk_pool, q);
    note.marks[note.nmarks++] = (PassMark){q, key};
}

static void mk_add(uint64_t key, uint64_t ns, int pass) {
    uint32_t i = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 52) % MK_KEYS;
    for (int k = 0; k < MK_KEYS; k++, i = (i + 1) % MK_KEYS)
        if (mk_sum[i].key == key || (!mk_sum[i].ns && !mk_sum[i].n)) {
            mk_sum[i].key = key, mk_sum[i].ns += ns, mk_sum[i].n += (uint64_t)pass;
            return;
        }
}

static int mk_cmp(const void *a, const void *b) {
    uint64_t x = ((const uint64_t *)a)[1], y = ((const uint64_t *)b)[1];
    return x < y ? 1 : x > y ? -1 : 0;
}

// The part's marks with its own start and end, in timestamp order (completion thread).
static void mk_read(const TsRead *t, uint64_t s, uint64_t e) {
    const PartNote *n = &t->note;
    uint64_t (*m)[2] = malloc((n->nmarks + 2) * sizeof *m);
    if (!m) return;
    uint32_t k = 0;
    // From the part's start, or the end of the part before when they overlap (as in gpu avg), to its first mark.
    m[k][0] = s > ts_last_end ? s : ts_last_end, m[k++][1] = 2 | 253 << 2;
    for (uint32_t i = 0; i < n->nmarks; i++) {
        uint64_t v;
        if (vkGetQueryPoolResults(vk_ctx()->device, mk_pool, n->marks[i].q, 1, sizeof v, &v, sizeof v, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
            continue;
        m[k][0] = v & ts_mask, m[k++][1] = n->marks[i].key;
    }
    for (uint32_t i = 1; i < k; i++)   // insertion sort by time: marks come nearly in order
        for (uint32_t j = i; j > 0 && m[j - 1][0] > m[j][0]; j--) {
            uint64_t a = m[j][0], b = m[j][1];
            m[j][0] = m[j - 1][0], m[j][1] = m[j - 1][1], m[j - 1][0] = a, m[j - 1][1] = b;
        }
    m[k][0] = e > m[k - 1][0] ? e : m[k - 1][0], m[k][1] = 0;
    for (uint32_t i = 0; i < k; i++)
        mk_add(m[i][1], (uint64_t)((double)(m[i + 1][0] - m[i][0]) * ts_period), m[i][1] != 0);
    free(m);
}

// Every 60-frame window (gpu_stats); the list every 10 windows.
static void mk_report(void) {
    if (mk_on != 1 || (mk_frames += 60) < 600) return;
    static uint64_t list[MK_KEYS][2];
    uint64_t total = 0;
    int nl = 0;
    for (int i = 0; i < MK_KEYS; i++)
        if (mk_sum[i].ns) list[nl][0] = (uint64_t)i, list[nl++][1] = mk_sum[i].ns, total += mk_sum[i].ns;
    qsort(list, (size_t)nl, sizeof list[0], mk_cmp);
    double f = (double)mk_frames;
    uint64_t cs = 0, ncs = 0;
    for (int j = 0; j < nl; j++)
        if ((mk_sum[list[j][0]].key & 0x3ff) == (252 << 2 | 2)) cs += list[j][1], ncs += mk_sum[list[j][0]].n;
    rt_log("perf: pass gpu over %llu frames: %.2f ms a frame in %d keys; dispatches %.2f ms, %.1f a frame",
           (unsigned long long)mk_frames, total / 1e6 / f, nl, cs / 1e6 / f, ncs / f);
    for (int j = 0; j < nl && j < 40; j++) {
        uint64_t key = mk_sum[list[j][0]].key;
        if (!key) {
            rt_log("perf:   outside passes, after a pass end %.2f ms", list[j][1] / 1e6 / f);
            continue;
        }
        if (!(key & 1) && (key >> 2 & 255) == 252) {
            rt_log("perf:   outside passes, dispatch of %016llx (top bits cut) %.2f ms, %.1f a frame",
                   (unsigned long long)(key >> 10), list[j][1] / 1e6 / f, mk_sum[list[j][0]].n / f);
            continue;
        }
        if (!(key & 1)) {
            rt_log("perf:   outside passes, from op %s %.2f ms, %.1f a frame",
                   key >> 2 == 255 ? "(mirror prologue)" : key >> 2 == 254 ? "(depth twin copy)" : key >> 2 == 253 ? "(start of a part)" : key >> 2 == 251 ? "(dispatch)" : nvn_op_name((int)(key >> 2)), list[j][1] / 1e6 / f, mk_sum[list[j][0]].n / f);
            continue;
        }
        rt_log("perf:   %4llux%-4llu %llu colour fmt %llu depth fmt %llu samples %llu: %.2f ms, %.1f passes a frame",
               (unsigned long long)(key >> 1 & 0x3fff), (unsigned long long)(key >> 15 & 0x3fff),
               (unsigned long long)(key >> 29 & 15), (unsigned long long)(key >> 33 & 0x3ff),
               (unsigned long long)(key >> 43 & 0x3ff), (unsigned long long)(key >> 53 & 15), list[j][1] / 1e6 / f,
               mk_sum[list[j][0]].n / f);
    }
    memset(mk_sum, 0, sizeof mk_sum);
    mk_frames = 0;
}

static void slow_part(const TsRead *t, double ms) {
    static double slow_ms = -1;
    static int lines;
    if (slow_ms < 0) {
        const char *e = cfg_get("DKB_PERF_SLOW_GPU_MS");
        slow_ms = e && atof(e) > 0 ? atof(e) : 100;
    }
    if (!t->noted || ms < slow_ms || lines >= 200) return;
    lines++;
    const PartNote *n = &t->note;
    char st[NOTE_PAIRS * 36 + 8] = "", *p = st;
    for (uint32_t i = 0; i < n->pairs; i++)
        p += snprintf(p, (size_t)(st + sizeof st - p), " %016llx/%016llx", (unsigned long long)n->a[i], (unsigned long long)n->b[i]);
    rt_log("perf: a GPU part of submission %llu ran %.1f ms: %u draws (%u indirect), %u dispatches (%u indirect); largest "
           "direct one %llu (%016llx/%016llx); stages%s%s", (unsigned long long)t->fence, ms, n->draws + n->draws_ind,
           n->draws_ind, n->dispatches + n->dispatches_ind, n->dispatches_ind, (unsigned long long)n->max_work,
           (unsigned long long)n->max_a, (unsigned long long)n->max_b, n->pairs ? st : " none",
           n->pairs == NOTE_PAIRS ? " ..." : "");
    // The indirect draws' arguments as they are now, after the GPU used them: the game may already have written the
    // next frame's, and a pool freed meanwhile is skipped (plat_mem_readable).
    uint64_t total = 0, max = 0;
    uint32_t read = 0, best = 0, w[5] = {0}, bw[5] = {0};
    for (uint32_t i = 0; i < n->nargs; i++) {
        if (n->args[i].size || !plat_mem_readable(n->args[i].addr, sizeof w)) continue;
        memcpy(w, (const void *)(uintptr_t)n->args[i].addr, sizeof w);
        uint64_t work = (uint64_t)w[0] * w[1];   // indices x instances
        read++, total += work;
        if (work >= max) max = work, best = i, memcpy(bw, w, sizeof w);
    }
    if (n->draws_ind)
        rt_log("perf:   its indirect draws: %u of %u arguments read back, %llu indices x instances in all; the largest "
               "%llu (%u indices from %u, vertex offset %d, %u instances from %u; %016llx/%016llx)", read, n->draws_ind,
               (unsigned long long)total, (unsigned long long)max, bw[0], bw[2], (int32_t)bw[3], bw[1], bw[4],
               (unsigned long long)(read ? n->args[best].a : 0), (unsigned long long)(read ? n->args[best].b : 0));
    if (!read) return;
    // Who stored over those arguments earlier in this part: the last shader write that covers them before the draw.
    // None means the CPU or an earlier part wrote them, or a shader whose storage the host bound to a stand-in.
    uint64_t at = n->args[best].addr, by = 0;
    uint32_t writes = 0;
    for (uint32_t i = 0; i < best; i++)
        if (n->args[i].size && at + sizeof w > n->args[i].addr && at < n->args[i].addr + n->args[i].size)
            writes++, by = n->args[i].a;
    if (writes)
        rt_log("perf:   the largest one's arguments at %#llx were written in this part by %u shader stores, the last by %016llx",
               (unsigned long long)at, writes, (unsigned long long)by);
    else
        rt_log("perf:   the largest one's arguments at %#llx were not written by a shader earlier in this part",
               (unsigned long long)at);
}

static void ts_read_cb(void *arg) {   // completion thread, in submission order
    TsRead *t = arg;
    VkCtx *c = vk_ctx();
    uint64_t v[2];
    if (vkGetQueryPoolResults(c->device, ts_pool, 2 * t->pair, 2, sizeof v, v, sizeof v[0], VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        uint64_t s = v[0] & ts_mask, e = v[1] & ts_mask;
        if (e >= s) {
            double ms = (double)(e - s) * ts_period / 1e6;
            slow_part(t, ms);
            if (mk_on == 1) {
                if (t->prologue) mk_add(2 | 255 << 2, (uint64_t)((double)(e - s) * ts_period), 1);
                else mk_read(t, s, e);
            }
            // The mirror copies of a prologue: the first use of a large pool copies all of it (450 MiB for the terrain
            // arena of a layer, #397), and the part after it waits for the copy on the GPU.
            static int pro_lines;
            if (t->prologue && ms >= 10.0 && pro_lines < 32) {
                pro_lines++;
                rt_log("perf: the mirror prologue of submission %llu ran %.1f ms on the GPU", (unsigned long long)t->fence, ms);
            }
            uint64_t from = s > ts_last_end ? s : ts_last_end;
            if (e > from) {
                int64_t ns = (int64_t)((double)(e - from) * ts_period);
                plat_add64(&ts_busy_ns, ns);
                ts_busy_total += (uint64_t)ns;
                perf_gpu_busy((uint64_t)ns);
            }
            if (e > ts_last_end) ts_last_end = e;
            plat_inc64(&ts_parts);
        } else plat_inc64(&ts_missed);   // the counter wrapped
    } else plat_inc64(&ts_missed);
    __atomic_store_n(&ts_busy[t->pair], 0, __ATOMIC_RELEASE);
    free(t->note.args);
    free(t->note.marks);
    free(t);
}

// The GPU busy clock of DKB_GPU_TIMESTAMPS (vk_exec_xfer.c counter_cb). vk_sync_busy_clock_on times every part from
// then on; vk_sync_part_pair is the pair of the part being recorded (recording thread), -1 untimed. vk_sync_busy_at
// (completion thread, in a callback of that part, so before its ts_read_cb) gives the GPU busy ns up to the GPU
// timestamp g taken inside the part: the busy time of the parts before it plus the part's own time up to g.
void vk_sync_busy_clock_on(void) { __atomic_store_n(&ts_for_busy, 1, __ATOMIC_RELAXED); }
int vk_sync_part_pair(void) { return ts_cur; }
int vk_sync_busy_at(int pair, uint64_t g, uint64_t *ns) {
    uint64_t s;
    if (pair < 0 || ts_state != 1 ||
        vkGetQueryPoolResults(vk_ctx()->device, ts_pool, 2 * (uint32_t)pair, 1, sizeof s, &s, sizeof s,
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return 0;
    s &= ts_mask, g &= ts_mask;
    uint64_t from = s > ts_last_end ? s : ts_last_end;
    *ns = ts_busy_total + (g > from ? (uint64_t)((double)(g - from) * ts_period) : 0);
    return 1;
}

// The pair a new command buffer times, claimed (sub_lock held), -1 untimed. The commands that write it are ts_open's.
static int ts_pick(void) {
    if (ts_state != 1 || !ts_timing()) {
        if (ts_state || !ts_timing()) return -1;
        ts_setup(vk_ctx());   // the overlay turned full: timestamps from now on
        if (ts_state != 1) return -1;
    }
    uint32_t p = ts_next % TS_PAIRS;
    if (__atomic_load_n(&ts_busy[p], __ATOMIC_ACQUIRE)) { plat_inc64(&ts_missed); return -1; }
    ts_next++;
    ts_busy[p] = 1;
    return (int)p;
}

static void ts_write_start(VkCommandBuffer cb, int p) {
    if (p < 0) return;
    vkCmdResetQueryPool(cb, ts_pool, 2 * (uint32_t)p, 2);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts_pool, 2 * (uint32_t)p);
}

// At the start of a command buffer (sub_lock held): the pair it times, -1 untimed.
static int ts_open(VkCommandBuffer cb) {
    int p = ts_pick();
    ts_write_start(cb, p);
    return p;
}

// At its end, before vkEndCommandBuffer; fence: the value whose completion covers it. The note's argument list moves
// to the reader.
static void ts_close(VkCommandBuffer cb, int pair, uint64_t fence, PartNote *n) {
    if (pair < 0) {
        if (n) free(n->args), n->args = NULL, free(n->marks), n->marks = NULL;
        return;
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts_pool, 2 * (uint32_t)pair + 1);
    TsRead *t = calloc(1, sizeof *t);
    if (!t) rt_fatal("vk: out of memory");
    t->pair = (uint32_t)pair, t->fence = fence;
    if (n) t->note = *n, t->noted = 1, n->args = NULL, n->marks = NULL;
    else t->prologue = 1;   // prologue is the one caller without a note
    vk_completion_add(fence, ts_read_cb, t);
}

// Begins the part: vkBeginCommandBuffer, the submit crumb, the start timestamp, then rec_begin. DKB_REC_BEGIN=1 has
// the recorder thread make the first three (rec_begin_part).
static void part_begin(VkCommandBuffer cb, uint64_t fence) {
    ts_cur = ts_pick();
    memset(&note, 0, sizeof note);
    if (rec_begin_part(cb, fence, ts_cur, ts_pool)) return;
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    vk_crumb(cb, VK_CRUMB_SUBMIT, fence);
    ts_write_start(cb, ts_cur);
    rec_begin(cb);
}

static void ts_end(VkCommandBuffer cb, uint64_t fence) {
    ts_close(cb, ts_cur, fence, &note);
    ts_cur = -1;
}

// An empty submission records no command buffer: its pair is never written.
static void ts_drop(void) {
    free(note.args), note.args = NULL, free(note.marks), note.marks = NULL;
    if (ts_cur < 0) return;
    __atomic_store_n(&ts_busy[ts_cur], 0, __ATOMIC_RELEASE);
    ts_cur = -1;
}

static void gpu_stats(PerfGpu *g) {
    g->have_gpu = ts_state == 1;
    g->gpu_ns = (uint64_t)plat_xchg64(&ts_busy_ns, 0);
    g->gpu_parts = (uint64_t)plat_xchg64(&ts_parts, 0);
    g->gpu_missed = (uint64_t)plat_xchg64(&ts_missed, 0);
    g->have_vram = vk_mem_vram(&g->vram_used, &g->vram_budget, &g->vram_exact);
    vk_upload_perf(&g->up_gpu_ns, &g->up_timed, &g->up_batches, &g->up_wait_ns, &g->up_bytes);
    mk_report();
}

// Weak stand-in for vk_exec.c's replay: only empty recordings ({OP_BEGIN, OP_END}) can be submitted.
WEAK int vk_exec_record(VkCommandBuffer cb, const uint64_t *handles, int n, uint64_t fence, uint64_t submitted_ticks) {
    (void)cb, (void)fence, (void)submitted_ticks;
    for (int i = 0; i < n; i++) {
        const op_hdr *h = handles[i] ? nvn_op_first(handles[i]) : NULL;
        if (!h || h->op != OP_BEGIN || h->size < sizeof *h || nvn_op_next(h)->op != OP_END)
            rt_fatal("vk: op replay is not linked");
    }
    return 0;
}

// DKB_FENCE_EARLY without vk_exec.c (probes): never splits.
WEAK void vk_exec_fe_arm(int on) { (void)on; }
WEAK int vk_exec_fe_stopped(void) { return 0; }
WEAK int vk_exec_record_resume(VkCommandBuffer cb, const uint64_t *handles, int n, uint64_t fence, uint64_t submitted_ticks) {
    (void)cb, (void)handles, (void)n, (void)fence, (void)submitted_ticks;
    rt_fatal("vk: op replay is not linked");
    return 0;
}

// How many 100 ms waits in a row may time out with the timeline standing still before the GPU counts as hung: 30 s, or
// DKB_GPU_HANG_S seconds (0: never). Timeouts are counted, not wall time, so a suspended PC or a process stopped in a
// debugger adds nothing.
static unsigned hang_limit(void) {
    const char *e = cfg_get("DKB_GPU_HANG_S");
    long s = e && *e ? strtol(e, NULL, 10) : 30;
    return s <= 0 ? 0 : s > 3600 ? 36000u : (unsigned)s * 10u;
}

// A submission the GPU never finishes: some hangs (NVIDIA Xid 109, RADV's "GPU hang" reset) leave every call returning
// VK_SUCCESS or VK_TIMEOUT, so no thread reaches vk_device_fault_report and the log ends without a word. The report is
// written as for a lost device and the process ends. The checkpoint and fault queries are specified for a lost device
// only; on a device that hangs without saying so they are the one way to learn which draw was in flight, and the
// process exits right after (Hookshot does the same, gpu/vk/vk_replay.cpp gpu_hang_watch_start, db35b122: a watch thread
// there, the counting of stalled waits here).
static void gpu_hang(uint64_t want, uint64_t newest, unsigned waits) {
    rt_log("vk: GPU hang: submission %llu of %llu issued has not finished after %u s without the device reporting a loss",
           (unsigned long long)want, (unsigned long long)newest, waits / 10);
    vk_device_fault_report(VK_ERROR_DEVICE_LOST);
    rt_fatal("vk: the GPU stopped answering (no submission finished for %u s; DKB_GPU_HANG_S=0 turns this check off)",
             waits / 10);
}

// Waits for the GPU to reach value, in the completion thread's 100 ms steps, and ends the process with the same report
// when the timeline does not move for DKB_GPU_HANG_S. For a thread that waits while it holds a lock a completion
// callback may take (vk_memory.c fe_guard_check holds shadow_lock and gen_lock): there the completion thread can block
// in that callback before it counts a stalled wait, so its own check would never fire.
void vk_sync_wait_gpu(uint64_t value) {
    VkCtx *c = vk_ctx();
    const unsigned limit = hang_limit();
    unsigned stalled = 0;
    uint64_t last = 0;
    for (;;) {
        VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                                  .pSemaphores = &c->timeline, .pValues = &value};
        VkResult r = vkWaitSemaphores(c->device, &wi, 100000000ull);
        if (r == VK_SUCCESS) return;
        if (r != VK_TIMEOUT) {
            vk_device_fault_report(r);
            rt_fatal("vk: wait for value %llu failed (%d; device lost?)", (unsigned long long)value, (int)r);
        }
        uint64_t reached = 0;
        vkGetSemaphoreCounterValue(c->device, c->timeline, &reached);
        stalled = reached == last ? stalled + 1 : 0;   // waits in a row with the timeline at the same value
        last = reached;
        if (limit && stalled >= limit) gpu_hang(reached + 1, __atomic_load_n(&issued, __ATOMIC_ACQUIRE), stalled);
    }
}

static void completion_main(void *arg) {
    VkCtx *c = arg;
    const unsigned limit = hang_limit();
    unsigned stalled = 0;   // waits in a row that timed out with the timeline at the same value
    plat_mutex_lock(&st_lock);
    for (;;) {
        while (!stop && done == issued && !(qn && queue[qhead].fence <= done))
            plat_cond_wait(&cv_work, &st_lock);
        if (stop) break;
        uint64_t reached = done;
        if (issued > done) {
            uint64_t want = done + 1;
            plat_mutex_unlock(&st_lock);
            VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                                      .pSemaphores = &c->timeline, .pValues = &want};
            VkResult r = vkWaitSemaphores(c->device, &wi, 100000000ull);   // 100 ms: stop is checked between waits
            if (r != VK_SUCCESS && r != VK_TIMEOUT) {
                vk_device_fault_report(r);
                rt_fatal("vk: vkWaitSemaphores failed (%d; device lost?)", (int)r);
            }
            vkGetSemaphoreCounterValue(c->device, c->timeline, &reached);
            stalled = r == VK_TIMEOUT && reached < want ? stalled + 1 : 0;
            if (limit && stalled >= limit) gpu_hang(want, __atomic_load_n(&issued, __ATOMIC_ACQUIRE), stalled);
            plat_mutex_lock(&st_lock);
            if (reached > issued) reached = issued;
        }
        while (qn && queue[qhead].fence <= reached) {
            Pending p = queue[qhead++];
            qn--;
            plat_mutex_unlock(&st_lock);
            p.fn(p.arg);
            plat_mutex_lock(&st_lock);
        }
        if (reached > done) {
            plat_mutex_unlock(&st_lock);
            vk_mem_collect();
            plat_mutex_lock(&st_lock);
            // A callback queued for a reached value meanwhile (vk_completion_add_early) runs before the value counts as
            // done: from here to the store st_lock is held, and vk_completion_add_early runs its own once it is.
            if (qn && queue[qhead].fence <= reached) continue;
            __atomic_store_n(&done, reached, __ATOMIC_RELEASE);
            plat_cond_broadcast(&cv_done);
        }
    }
    plat_mutex_unlock(&st_lock);
    return;
}

void vk_sync_start(void) {
    if (__atomic_load_n(&started, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&start_lock);
    if (!started) {
        if (!vk_init()) rt_fatal("vk: no usable Vulkan device (see the vk: lines above; DKB_GPU=null runs without a GPU)");
        VkCtx *c = vk_ctx();
        VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                      .queueFamilyIndex = c->gfx_family};
        if (vkCreateCommandPool(c->device, &pi, NULL, &cmd_pool) != VK_SUCCESS) rt_fatal("vk: submission command pool");
        if (!ts_state && ts_timing()) ts_setup(c);
        perf_gpu_stats = gpu_stats;
        uint64_t now = 0;
        vkGetSemaphoreCounterValue(c->device, c->timeline, &now);
        if (issued > now) {   // a new device after vk_shutdown: values keep increasing for the front end
            VkSemaphoreSignalInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = c->timeline,
                                        .value = issued};
            if (vkSignalSemaphore(c->device, &si) != VK_SUCCESS) rt_fatal("vk: timeline restart at %llu", (unsigned long long)issued);
            now = issued;
        }
        plat_mutex_lock(&st_lock);
        issued = done = now;
        if (reserved < now) reserved = now;
        stop = 0;
        plat_mutex_unlock(&st_lock);
        vk_mem_protect_until(now);
        completion_thread = plat_thread_new(completion_main, c, "vk completion");
        if (!completion_thread) rt_fatal("vk: cannot start the completion thread");
        __atomic_store_n(&started, 1, __ATOMIC_RELEASE);
        vk_astc_mode();   // decides DKB_ASTC and builds the ASTC decoder now, not at the first ASTC upload
    }
    plat_mutex_unlock(&start_lock);
}

// The index of a command buffer the GPU no longer uses, claimed for value `fence`. Called with sub_lock held; may move
// slots[].
static int claim_slot(VkCtx *c, uint64_t fence) {
    uint64_t gpu = 0;
    vkGetSemaphoreCounterValue(c->device, c->timeline, &gpu);
    for (int i = 0; i < nslots; i++)
        if (slots[i].fence <= gpu) {
            slots[i].fence = fence;
            return i;
        }
    CmdSlot *n = realloc(slots, sizeof *n * (size_t)(nslots + 1));
    if (!n) rt_fatal("vk: out of memory (command buffers)");
    slots = n;
    CmdSlot *s = &slots[nslots];
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmd_pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    if (vkAllocateCommandBuffers(c->device, &ai, &s->cb) != VK_SUCCESS) rt_fatal("vk: command buffer allocation");
    s->fence = fence;
    return nslots++;
}

static CmdSlot *take_slot(VkCtx *c, uint64_t fence) {
    cur_slot = claim_slot(c, fence);
    return &slots[cur_slot];
}

// vkQueueSubmit2 under the queue lock, for every submission of a part from here and from the recorder thread
// (vk_rec.c). A call that takes over 10 ms gets a line, with the wait for the queue lock apart (the first 32, then one
// every 64): the first submission that references a newly imported or allocated large buffer may pay the driver's
// residency work for it there (#397).
// frame: the Reflex frame number the submission's work belongs to (vk_reflex.c vk_reflex_submit_id), 0 none. When it
// gets an id, the submission goes out as a copy with VkLatencySubmissionPresentIdNV chained in front of its pNext, so
// the driver books the GPU work to that frame; the check and the queue's order are one thing under the queue lock.
VkResult vk_sync_queue_submit(const VkSubmitInfo2 *si, VkFence fence, uint64_t value, uint64_t frame) {
    static int32_t slow;
    uint64_t ph = perf_ph_begin_cpu();   // a part submitted from inside the replay (split_impl), DKB_TRACE=perf
    uint64_t t0 = kern_now_ns();
    vk_queue_lock();
    uint64_t t1 = kern_now_ns();
    VkResult r;
    uint64_t id = vk_reflex_submit_id(frame);
#ifdef VK_NV_low_latency2
    if (id) {
        VkLatencySubmissionPresentIdNV tag = {.sType = VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV,
                                              .pNext = si->pNext, .presentID = id};
        VkSubmitInfo2 tagged = *si;
        tagged.pNext = &tag;
        r = vkQueueSubmit2(vk_ctx()->gfx_queue, 1, &tagged, fence);
    } else
#endif
    {
        (void)id;
        r = vkQueueSubmit2(vk_ctx()->gfx_queue, 1, si, fence);
    }
    uint64_t t2 = kern_now_ns();
    vk_queue_unlock();
    perf_ph_end(PERF_PH_SUBMIT, ph);
    if (t2 - t1 > 10000000ull) {
        long n = plat_inc32(&slow);
        if (n <= 32 || n % 64 == 0)
            rt_log("vk: vkQueueSubmit2 of a part of value %llu (%u command buffers) took %.1f ms, after %.1f ms waiting "
                   "for the queue lock (slow submit %ld)", (unsigned long long)value, si->commandBufferInfoCount,
                   (t2 - t1) / 1e6, (t1 - t0) / 1e6, n);
    }
    return r;
}

// The copies the replay's first accesses to VRAM mirrors queued (vk_memory.c), in a command buffer of their own that is
// submitted right before the part that needs them and timed like a part; VK_NULL_HANDLE when there are none. After the
// part was recorded, sub_lock held; may move slots[].
// First brings the shadow storage up to date with the CPU's writes, which needs no command buffer.
// cmd_pool is externally synchronised and the recorder thread may be using it: with DKB_REC_BEGIN=1, part_begin queues
// the next part's vkBeginCommandBuffer into the ring, and vk_sync_split_insert comes after that. The ring is drained
// before the pool is touched here (a no-op after rec_end_cb, which drains it already).
// DKB_TRACE=perf: a part of the replay (perf.c ph_frame) when the recording calls it (a split part's); the
// submission's last prologue comes after the recording and is counted only in the mirror line's prologue time.
static VkCommandBuffer prologue_impl(VkCtx *c, uint64_t fence, uint32_t upto);
static VkCommandBuffer prologue_for(VkCtx *c, uint64_t fence, uint32_t upto) {
    uint64_t ph = perf_ph_begin_cpu();
    VkCommandBuffer cb = prologue_impl(c, fence, upto);
    perf_ph_end(PERF_PH_PROLOGUE, ph);
    return cb;
}
static VkCommandBuffer prologue(VkCtx *c, uint64_t fence) { return prologue_for(c, fence, UINT32_MAX); }

// DKB_SHADOW_RESYNC (on by default; 0 as before): the shadow storage is synced a second time once the part's mirror
// copies are recorded (prologue_impl).
static int shadow_resync(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("SHADOW_RESYNC", "1") != 0;
    return on;
}

static VkCommandBuffer prologue_impl(VkCtx *c, uint64_t fence, uint32_t upto) {
    vk_mem_shadow_sync_pools();   // shadow storage: the CPU's writes go in before the part is submitted
    if (!vk_mem_mirror_pending_for(upto)) {
        vk_mem_shadow_sync_done();
        vk_mem_mirror_part_done(upto);
        return VK_NULL_HANDLE;
    }
    rec_drain();
    int i = claim_slot(c, fence);   // before reading slots: the claim may move it
    VkCommandBuffer cb = slots[i].cb;
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    int pair = ts_open(cb);
    vk_mem_mirror_prologue(cb, fence, upto);
    // The copies just recorded go from the shadow to the mirrors, and the GPU reads the shadow when it runs them. A
    // thread recording slices of a held pass (vk_exec.c par_defer) may resolve a pool after the sync above and queue
    // its pages, or its new mirror's first fill, before the copy list was taken: the mirror then got the shadow's old
    // bytes for them and the pages counted as uploaded, and stray triangles crossed the scene with two pass ends held
    // (#479). The list is closed now, so a second sync covers the pools marked since the first one: those resolved
    // since, and those whose mirror queued pages or a first fill since (vk_memory.c mirror_sync and mirror_create mark
    // the pool themselves, because the first sync may have taken the mark of the resolve that came before them).
    // Center of the Divide (3.2.0, 4 replay threads, a recorded walk with a shot every second): no run of 5 had a
    // stray triangle against 3 of 3 without it.
    if (shadow_resync()) vk_mem_shadow_sync_pools();
    vk_mem_shadow_sync_done();
    ts_close(cb, pair, fence, NULL);
    vkEndCommandBuffer(cb);
    return cb;
}

// The parts vk_sync_split_defer left open, oldest first: command buffer, the value it belongs to, timing, write-back tag (sub_lock).
#define HELD_MAX 8
static struct { int ts; VkCommandBuffer cb; uint64_t fence; uint32_t wb_tag; PartNote note; } held[HELD_MAX];
static int held_head, held_n;

// Replay thread (sub_lock), as it collects a pass's slices (vk_exec.c par_notes). held_front: the slices execute in the
// oldest held part (vk_sync_split_finish), else in the part being recorded. An untimed target drops the note.
void vk_sync_note_merge(VkSyncNote *n, int held_front) {
    if (!n) return;
    PartNote *to = NULL;
    if (held_front) {
        if (held_n && held[held_head].ts >= 0) to = &held[held_head].note;
    } else if (ts_cur >= 0) to = &note;
    if (to) note_fold(to, n);
    free(n->args);
    free(n);
}

// The Reflex frame the thread about to call submit_sync (vk_backend.c) gives its parts: set before it, cleared after,
// so a submission made after it by anything else (the present blit) carries none. Written by the thread that submits
// (vk_sync_submit_guest runs under the sub_lock) and read by that thread, or copied by it to the recorder (rec_submit).
static uint64_t latency_frame_now;
void vk_sync_set_latency_frame(uint64_t frame) { __atomic_store_n(&latency_frame_now, frame, __ATOMIC_RELAXED); }
static uint64_t latency_frame(void) { return __atomic_load_n(&latency_frame_now, __ATOMIC_RELAXED); }

static void held_none(const char *where) {
    if (held_n) rt_fatal("vk: %s while %d split parts are still held back (vk_sync_split_finish)", where, held_n);
}

static VkCommandBuffer split_impl(int wait) {
    held_none("a split");
    VkCtx *c = vk_ctx();
    VkFence prefix = VK_NULL_HANDLE;
    if (wait) {
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(c->device, &fi, NULL, &prefix) != VK_SUCCESS) rt_fatal("vk: prefix fence allocation");
    }
    VkCommandBuffer cb = slots[cur_slot].cb;
    ts_end(cb, cur_fence);
    int by_rec = rec_end_cb(cb, 0, 0);   // every command of the part is in cb, ended by its recorder
    if (!by_rec) vkEndCommandBuffer(cb);
    vk_upload_flush(0);   // the uploads this part asked for precede it in queue order
    VkCommandBuffer pro = prologue(c, cur_fence);
    VkCommandBufferSubmitInfo cbi[2] = {{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = pro},
                                        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb}};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = pro ? 2 : 1,
                        .pCommandBufferInfos = pro ? cbi : cbi + 1};
    // The recorder submits a part it ended while the replay goes on (rec_submit). A part that is waited for below, or
    // that the recorder did not end, is submitted here.
    VkResult r = VK_SUCCESS;
    if (wait || !by_rec || !rec_submit(pro, cb, cur_fence, latency_frame()))
        r = vk_sync_queue_submit(&si, prefix, cur_fence, latency_frame());
    if (r != VK_SUCCESS) {
        vk_device_fault_report(r);
        rt_fatal("vk: vkQueueSubmit2 of a part of value %llu failed (%d)", (unsigned long long)cur_fence, (int)r);
    }
    if (wait) {
        // The full submission's timeline value is not signalled yet. Wait only for this prefix, without running its
        // final completion callbacks or releasing the resources/command slots protected by cur_fence.
        uint64_t t0 = perf_begin();
        r = vkWaitForFences(c->device, 1, &prefix, VK_TRUE, UINT64_MAX);
        perf_end(PERF_FENCE, t0);
        perf_gpu_wait(t0);
        if (r != VK_SUCCESS) {
            vk_device_fault_report(r);
            rt_fatal("vk: wait for a prefix of value %llu failed (%d)", (unsigned long long)cur_fence, (int)r);
        }
        vkDestroyFence(c->device, prefix, NULL);
    }
    CmdSlot *s = take_slot(c, cur_fence);   // the submitted part keeps its slot until the value is reached
    part_begin(s->cb, cur_fence);
    return s->cb;
}

VkCommandBuffer vk_sync_split(void) { return split_impl(0); }

VkCommandBuffer vk_sync_split_defer(uint32_t wb_tag) {
    if (held_n == HELD_MAX) rt_fatal("vk: more than %d split parts held back", HELD_MAX);
    VkCommandBuffer cb = slots[cur_slot].cb;
    rec_end();   // the recorder has made every call queued for cb; cb stays open, and its slot claimed for cur_fence
    typeof(held[0]) *h = &held[(held_head + held_n++) % HELD_MAX];
    h->cb = cb, h->fence = cur_fence, h->ts = ts_cur, h->wb_tag = wb_tag, h->note = note;
    ts_cur = -1, note.args = NULL, note.marks = NULL;   // the note's lists moved to the held part
    vk_upload_flush(0);   // the uploads the part asked for so far precede it in queue order
    CmdSlot *s = take_slot(vk_ctx(), cur_fence);
    part_begin(s->cb, cur_fence);
    return s->cb;
}

// The recorder is drained first and records nothing meanwhile: the open part and the one it is recording come from the
// same command pool, and this thread is its only producer. The uploads and mirror copies asked for since the held split
// (by the slices and by the replay of the parts after it) go to the queue ahead of the part: they are first uses in
// this submission, which the part did not make.
// The held part's last calls: the tail, the end timestamp, vkEndCommandBuffer. On the recorder thread, which recorded
// the rest of the part: the AMD driver of issue #5 did not cope with a part ended by another thread than the one that
// recorded it (vk_rec.c rec_end_cb), and the submitting thread waits meanwhile.
typedef struct { void (*tail)(VkCommandBuffer cb, void *arg); void *arg; typeof(held[0]) *h; } HeldEnd;
static void held_end(void *p) {
    HeldEnd *e = p;
    e->tail(e->h->cb, e->arg);
    ts_close(e->h->cb, e->h->ts, e->h->fence, &e->h->note);
    vkEndCommandBuffer(e->h->cb);
}

void vk_sync_split_finish(void (*tail)(VkCommandBuffer cb, void *arg), void *arg) {
    if (!held_n) return;
    typeof(held[0]) h = held[held_head];
    held_head = (held_head + 1) % HELD_MAX, held_n--;
    VkCtx *c = vk_ctx();
    HeldEnd e = {tail, arg, &h};
    if (rec_call(held_end, &e)) rec_drain();   // after the calls queued before it, then the wait for the end
    else rec_drain(), held_end(&e);
    vk_upload_flush(0);
    VkCommandBuffer pro = prologue_for(c, h.fence, h.wb_tag);
    VkCommandBufferSubmitInfo cbi[2] = {{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = pro},
                                        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = h.cb}};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = pro ? 2 : 1,
                        .pCommandBufferInfos = pro ? cbi : cbi + 1};
    rec_submit_wait();   // a part the recorder still submits comes first
    VkResult r = vk_sync_queue_submit(&si, VK_NULL_HANDLE, h.fence, latency_frame());
    if (r != VK_SUCCESS) {
        vk_device_fault_report(r);
        rt_fatal("vk: vkQueueSubmit2 of a held-back part of value %llu failed (%d)", (unsigned long long)h.fence, (int)r);
    }
}

// A part recorded by the helper thread (vk_spec.h) goes into the queue between two of the replay thread's: the caller
// has just split, so the part before is ended and on its way, and nothing of the part after is recorded yet. The ring
// may still hold that part's submit and, with DKB_REC_BEGIN=1, the next part's begin, so prologue drains it before it
// records the mirror copies from the same command pool.
// The recorder submits it in ring order, behind that part; without the recorder it is submitted here, once the
// recorder's own submits are through. Not timed (ts_open): the perf trace's GPU figure leaves a helper part out.
void vk_sync_split_insert(VkCommandBuffer cb) {
    held_none("a helper part");
    VkCtx *c = vk_ctx();
    vk_upload_flush(0);
    VkCommandBuffer pro = prologue(c, cur_fence);   // the mirrors the helper was first to use in this submission
    if (rec_submit(pro, cb, cur_fence, latency_frame())) return;
    rec_submit_wait();
    VkCommandBufferSubmitInfo cbi[2] = {{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = pro},
                                        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb}};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = pro ? 2 : 1,
                        .pCommandBufferInfos = pro ? cbi : cbi + 1};
    VkResult r = vk_sync_queue_submit(&si, VK_NULL_HANDLE, cur_fence, latency_frame());
    if (r != VK_SUCCESS) {
        vk_device_fault_report(r);
        rt_fatal("vk: vkQueueSubmit2 of a helper part of value %llu failed (%d)", (unsigned long long)cur_fence, (int)r);
    }
}

VkCommandBuffer vk_sync_split_wait(void) { return split_impl(1); }

// Asynchronous replay (vk_backend.c): the value the next queued submission or present will signal. Values are handed
// out in queue order and the replay thread submits them in that order, so each vk_sync_submit gets exactly its value.
uint64_t vk_sync_reserve(void) {
    vk_sync_start();
    plat_mutex_lock(&st_lock);
    if (reserved < issued) reserved = issued;
    uint64_t v = ++reserved;
    plat_mutex_unlock(&st_lock);
    return v;
}

// One submission: sub_lock held by the caller (submit_record, or vk_sync_submit_guest around the two halves of a split
// one). guest: a guest submission's start (a new texture-freshness epoch); the second half of a split one is not a new
// guest submission.
static uint64_t submit_locked(VkCtx *c, VkSyncRecordFn record, void *context, uint64_t submitted_ticks, int guest) {
    // Keep texture freshness stable while another guest submission is recording.
    if (guest) vk_texture_new_submit();
    vk_mem_dirty_submit();   // DKB_TRACE=dirty: what a mirror would upload before this submit
    uint64_t fence = __atomic_load_n(&issued, __ATOMIC_ACQUIRE) + 1;
    cur_fence = fence;
    // A texture alias can retire an image or view used earlier in this recording. Collection must wait for this
    // submission, including every split part, before the first command can reference those objects.
    vk_mem_protect_until(fence);
    CmdSlot *s = take_slot(c, fence);
    uint64_t t0 = perf_begin();
    int ph = perf_ph_replay_begin();   // DKB_TRACE=perf: the parts of the replay (perf.c ph_frame)
    part_begin(s->cb, fence);
    int recorded = record(s->cb, fence, submitted_ticks, context);
    held_none("the end of a submission");
    s = &slots[cur_slot];   // the last part (vk_sync_split)
    if (recorded) ts_end(s->cb, fence);
    else ts_drop();
    // The recorder is done with the part: the end-of-submission crumb, then the end, by the recorder when it records.
    if (!rec_end_cb(s->cb, VK_CRUMB_SUBMIT_END, fence)) vkEndCommandBuffer(s->cb);
    perf_ph_replay_end(ph);
    perf_replay(t0);
    if (rt_trace & RT_TRACE_PERF) {
        uint64_t created, taken;
        vk_exec_pool_counts(&created, &taken);
        perf_replay_totals(vk_exec_draws_total(), taken, created);
    }
    // After the recording: the uploads it asked for (and every earlier one) precede it in queue order.
    vk_upload_flush(0);
    VkCommandBuffer pro = prologue(c, fence);
    s = &slots[cur_slot];
    VkCommandBufferSubmitInfo cbi[2] = {{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = pro},
                                        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = s->cb}};
    VkSemaphoreSubmitInfo sig = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = c->timeline,
                                 .value = fence, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        .commandBufferInfoCount = (pro ? 1u : 0u) + (recorded ? 1u : 0u),
                        .pCommandBufferInfos = pro ? cbi : cbi + 1, .signalSemaphoreInfoCount = 1,
                        .pSignalSemaphoreInfos = &sig};
    VkResult r = vk_sync_queue_submit(&si, VK_NULL_HANDLE, fence, latency_frame());
    if (r != VK_SUCCESS) {
        vk_device_fault_report(r);
        rt_fatal("vk: vkQueueSubmit2 of value %llu failed (%d)", (unsigned long long)fence, (int)r);
    }
    s->fence = recorded ? fence : 0;
    plat_mutex_lock(&st_lock);
    __atomic_store_n(&issued, fence, __ATOMIC_RELEASE);
    plat_cond_broadcast(&cv_work);
    plat_mutex_unlock(&st_lock);
    static unsigned subs;
    if (++subs % 4096 == 0) rec_stats_log();
    return fence;
}

static uint64_t submit_record(VkSyncRecordFn record, void *context, uint64_t submitted_ticks, int guest) {
    if (!record) rt_fatal("vk: submission without a recorder");
    // The replay runs above the game's normal-priority threads. The game's loading threads fill every logical processor
    // on a 6-thread CPU during a level transition, and the replaying thread (the game's render thread, or the async
    // replay thread) then waited a quantum for each slice of CPU: replays of a few draws took 10 to 80 ms with under 1
    // ms of CPU. The rest of the frame keeps the thread's own priority.
    int prio = plat_thread_priority_get();
    if (prio < PLAT_PRIO_ABOVE_NORMAL) plat_thread_priority(PLAT_PRIO_ABOVE_NORMAL);
    vk_sync_start();
    VkCtx *c = vk_ctx();
    plat_mutex_lock(&sub_lock);
    uint64_t fence = submit_locked(c, record, context, submitted_ticks, guest);
    plat_mutex_unlock(&sub_lock);
    if (prio < PLAT_PRIO_ABOVE_NORMAL) plat_thread_priority(prio);
    return fence;
}

uint64_t vk_sync_submit_record(VkSyncRecordFn record, void *context, uint64_t submitted_ticks) {
    return submit_record(record, context, submitted_ticks, 0);
}

typedef struct { const uint64_t *handles; int n; } ReplayHandles;

static int record_handles(VkCommandBuffer cb, uint64_t fence, uint64_t submitted_ticks, void *context) {
    const ReplayHandles *r = context;
    return vk_exec_record(cb, r->handles, r->n, fence, submitted_ticks);
}

uint64_t vk_sync_submit(const uint64_t *handles, int n, uint64_t submitted_ticks) {
    ReplayHandles r = {handles, n};
    return vk_sync_submit_record(record_handles, &r, submitted_ticks);
}

static int record_resume(VkCommandBuffer cb, uint64_t fence, uint64_t submitted_ticks, void *context) {
    const ReplayHandles *r = context;
    return vk_exec_record_resume(cb, r->handles, r->n, fence, submitted_ticks);
}

// DKB_FENCE_EARLY (vk.h, vk_exec.c): 0 off, 1 on, 2 ab. Only with the replay on the submitting thread (each half takes
// the next value as it is submitted; the asynchronous replay hands values out at enqueue) and with the shadow storage;
// vk_exec_fe_arm leaves it off while DKB_OBJMV is on. Read once; ab is decided per submission.
static int fe_mode = -1;
static struct {
    uint64_t subs, splits, early, dirty[VK_FE_N], tail_ns, frame;
} fe_st;
static uint64_t fe_pair[2];   // sub_lock: vk_sync_fe_last
// DKB_FENCE_EARLY diagnostics: waits that found their value not done, by where it lies against the newest split
// (first half F, tail T): 0 at or below F, 1 the tail itself, 2 above it (a later submission), 3 no split yet.
static volatile uint64_t fe_lastF, fe_lastT;
static volatile int64_t fw_n[4], fw_ns[4];

void vk_sync_fe_last(uint64_t v[2]) {
    plat_mutex_lock(&sub_lock);
    v[0] = fe_pair[0], v[1] = fe_pair[1];
    plat_mutex_unlock(&sub_lock);
}

static int fe_ready(void) {
    if (fe_mode < 0) {
        int m = rt_knob("FENCE_EARLY", "0");
        const char *why = NULL;
        if (m && vk_replay_async()) why = "the replay is asynchronous (DKB_REPLAY_ASYNC)";
        else if (m && !vk_mem_shadow_on()) why = "no shadow storage (the GPU would read guest memory itself)";
        // vk_exec.c vk_exec_fe_arm never arms while the object store is on; read the setting itself, since
        // vk_objmv_on is set only at the replay's first submission.
        else if (m && nvn_ubo_obj_on()) why = "object motion vectors are on (DKB_OBJMV, on by default: objmv = 0 turns them off)";
        if (why) rt_log("vk: DKB_FENCE_EARLY off: %s", why), m = 0;
        else if (m)
            rt_log("vk: DKB_FENCE_EARLY=%s: the guest's fence before the upscaler and the passes after it, when they write "
                   "nothing the guest can see", m == 2 ? "ab (in the B blocks)" : "1");
        fe_mode = m;
    }
    return RT_KNOB_ON(fe_mode);
}

static void fe_log(void) {
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (!fe_st.frame) fe_st.frame = f;
    uint64_t per = (rt_trace & RT_TRACE_PERF) ? 60 : 600;
    if (f < fe_st.frame + per) return;
    uint64_t waits, wait_ns, spans, clears;
    vk_mem_fe_stats(&waits, &wait_ns, &spans, &clears);
    double nf = (double)(f - fe_st.frame);
    rt_log("vk: fence early frame %llu: %llu guest submissions, %llu split before the upscaler, %llu with the guest's "
           "fence before it; tails written to guest-visible memory: storage %llu, transfer/report %llu, mirrored target "
           "%llu, mirror %llu; tail recording %.3f ms a split; shadow guard: %.1f spans a frame, %llu waits (%.3f ms a "
           "frame), %llu ended without a wait",
           (unsigned long long)f, (unsigned long long)fe_st.subs, (unsigned long long)fe_st.splits,
           (unsigned long long)fe_st.early, (unsigned long long)fe_st.dirty[VK_FE_WRITE],
           (unsigned long long)fe_st.dirty[VK_FE_XFER], (unsigned long long)fe_st.dirty[VK_FE_TEX],
           (unsigned long long)fe_st.dirty[VK_FE_MIRROR], fe_st.splits ? fe_st.tail_ns / 1e6 / (double)fe_st.splits : 0.0,
           spans / nf, (unsigned long long)waits, wait_ns / 1e6 / nf, (unsigned long long)clears);
    int64_t n[4], ns[4];
    for (int k = 0; k < 4; k++) n[k] = __atomic_exchange_n(&fw_n[k], 0, __ATOMIC_RELAXED), ns[k] = __atomic_exchange_n(&fw_ns[k], 0, __ATOMIC_RELAXED);
    rt_log("vk: fence early frame %llu: fence waits a frame (count, ms): for a first half %.2f %.3f, for its tail %.2f %.3f, "
           "for a later submission %.2f %.3f, before any split %.2f %.3f", (unsigned long long)f, n[0] / nf, ns[0] / 1e6 / nf,
           n[1] / nf, ns[1] / 1e6 / nf, n[2] / nf, ns[2] / 1e6 / nf, n[3] / nf, ns[3] / 1e6 / nf);
    memset(&fe_st, 0, sizeof fe_st);
    fe_st.frame = f;
}

// The tail's effects at F (vk.h vk_fe_effect, vk_fe_ub_note), in recording order. The replay thread with sub_lock held
// adds them; they are handed to the completion queue only once the tail is on the GPU queue and the shadow guard is up,
// so no effect of the tail is visible to any guest thread before then.
typedef struct { void (*fn)(void *); void *arg; } FeEffect;
static FeEffect *fe_fx;
static int fe_nfx, fe_cfx;
typedef struct { uint64_t dst, size; uint8_t *data; } FeUb;
typedef struct { int n; FeUb u[]; } FeUbSet;
static FeUb *fe_ub;
static int fe_nub, fe_cub;

void vk_fe_effect(void (*fn)(void *), void *arg) {
    if (fe_nfx == fe_cfx) {
        fe_cfx = fe_cfx ? fe_cfx * 2 : 64;
        if (!(fe_fx = realloc(fe_fx, sizeof *fe_fx * (size_t)fe_cfx))) rt_fatal("vk: out of memory");
    }
    fe_fx[fe_nfx++] = (FeEffect){fn, arg};
}

void vk_fe_ub_note(uint64_t dst, const void *data, uint64_t size) {
    if (fe_nub == fe_cub) {
        fe_cub = fe_cub ? fe_cub * 2 : 64;
        if (!(fe_ub = realloc(fe_ub, sizeof *fe_ub * (size_t)fe_cub))) rt_fatal("vk: out of memory");
    }
    uint8_t *c = malloc(size);
    if (!c) rt_fatal("vk: out of memory");
    memcpy(c, data, size);
    fe_ub[fe_nub++] = (FeUb){dst, size, c};
}

// At F: the guest's copies of the tail's inline uniform updates, in order (what the write-back at the tail's value
// would have copied from the shadow: the same bytes, as no other write of the tail goes there unnoticed).
static void fe_ub_write(void *arg) {
    FeUbSet *s = arg;
    for (int i = 0; i < s->n; i++) {
        mem_thaw(s->u[i].dst, s->u[i].size);
        memcpy((void *)(uintptr_t)s->u[i].dst, s->u[i].data, s->u[i].size);
        vk_guest_written(s->u[i].dst, s->u[i].size);
    }
}

// At the tail's value: the GPU's bytes are in the shadow; the shadow takes the guest's bytes of the ranges again. The
// syncs in between skipped the ranges (pending GPU writes), so they are stamped as written once more: a guest write
// made there meanwhile, which no write-back overwrites here, reaches the shadow at the next sync (equal bytes are not
// copied).
static void fe_ub_done(void *arg) {
    FeUbSet *s = arg;
    for (int i = 0; i < s->n; i++) {
        vk_mem_gpu_pending_drop(s->u[i].dst, s->u[i].size);
        vk_guest_written(s->u[i].dst, s->u[i].size);
        free(s->u[i].data);
    }
    free(s);
}

static void fe_commit(uint64_t at, uint64_t tail) {
    for (int i = 0; i < fe_nfx; i++) vk_completion_add_early(at, fe_fx[i].fn, fe_fx[i].arg);
    fe_nfx = 0;
    if (!fe_nub) return;
    FeUbSet *s = malloc(sizeof *s + sizeof(FeUb) * (size_t)fe_nub);
    if (!s) rt_fatal("vk: out of memory");
    s->n = fe_nub;
    memcpy(s->u, fe_ub, sizeof(FeUb) * (size_t)fe_nub);
    fe_nub = 0;
    vk_completion_add_early(at, fe_ub_write, s);
    vk_completion_add(tail, fe_ub_done, s);
}

uint64_t vk_sync_submit_guest(const uint64_t *handles, int n, uint64_t submitted_ticks) {
    ReplayHandles r = {handles, n};
    if (!fe_ready()) return submit_record(record_handles, &r, submitted_ticks, 1);
    // DKB_FENCE_EARLY: as submit_record, with both halves under one hold of sub_lock (vk_exec.c vk_exec_fe_arm).
    int prio = plat_thread_priority_get();
    if (prio < PLAT_PRIO_ABOVE_NORMAL) plat_thread_priority(PLAT_PRIO_ABOVE_NORMAL);
    vk_sync_start();
    VkCtx *c = vk_ctx();
    plat_mutex_lock(&sub_lock);
    vk_exec_fe_arm(1);
    uint64_t f = submit_locked(c, record_handles, &r, submitted_ticks, 1);
    int split = vk_exec_fe_stopped();
    vk_exec_fe_arm(0);
    fe_st.subs++;
    fe_pair[0] = fe_pair[1] = 0;
    if (split) {
        uint64_t t0 = kern_now_ns();
        vk_texture_copy_small(f);   // before the tail in queue order: the guest's wait for f lands them without it
        __atomic_add_fetch(&vk_fe_gen, 1, __ATOMIC_RELAXED);
        __atomic_store_n(&vk_fe_mask, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&vk_fe_collect, 1, __ATOMIC_RELEASE);
        vk_fe_first = f;
        __atomic_store_n(&vk_fe_tail, 1, __ATOMIC_RELEASE);
        uint64_t tail = submit_locked(c, record_resume, &r, submitted_ticks, 0);
        __atomic_store_n(&vk_fe_tail, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&vk_fe_collect, 0, __ATOMIC_RELEASE);
        vk_fe_first = 0;
        uint32_t seen = __atomic_load_n(&vk_fe_mask, __ATOMIC_ACQUIRE);
        // Every kind counts, mirror writes too (an inline uniform update's own mirror write is not noted: its guest
        // copy is written at F, vk_fe_ub_note).
        uint32_t mask = seen;
        vk_mem_fe_guard(tail);   // the tail is on the queue: later shadow writes into its ranges wait for it
        fe_commit(mask ? tail : f, tail);   // its effects that need no GPU result: at F when the guest gets F
        fe_st.splits++, fe_st.tail_ns += kern_now_ns() - t0;
        for (int k = 0; k < VK_FE_N; k++)
            if (seen >> k & 1) fe_st.dirty[k]++;
        fe_pair[0] = f, fe_pair[1] = tail;
        __atomic_store_n(&fe_lastF, f, __ATOMIC_RELAXED), __atomic_store_n(&fe_lastT, tail, __ATOMIC_RELAXED);
        if (mask) f = tail;   // the tail wrote something the guest may read: its fence covers the tail, as before
        else fe_st.early++;
    }
    fe_log();
    plat_mutex_unlock(&sub_lock);
    if (prio < PLAT_PRIO_ABOVE_NORMAL) plat_thread_priority(prio);
    return f;
}

uint64_t vk_fe_first;

void vk_completion_add_early(uint64_t fence, void (*fn)(void *), void *arg) {
    plat_mutex_lock(&st_lock);
    if (fence <= done) {   // completion_main publishes done only with no queued callback at or below it
        plat_mutex_unlock(&st_lock);
        fn(arg);
        return;
    }
    plat_mutex_unlock(&st_lock);
    vk_completion_add(fence, fn, arg);
}

void vk_completion_add(uint64_t fence, void (*fn)(void *), void *arg) {
    plat_mutex_lock(&st_lock);
    if (qhead + qn == qcap) {
        if (qhead) {
            memmove(queue, queue + qhead, sizeof *queue * (size_t)qn);
            qhead = 0;
        } else {
            int cap = qcap ? qcap * 2 : 256;
            Pending *q = realloc(queue, sizeof *q * (size_t)cap);
            if (!q) rt_fatal("vk: out of memory (completion queue)");
            queue = q, qcap = cap;
        }
    }
    // In value order: values are queued in submit order, except a split submission's tail, whose effects that need no
    // GPU result go to its first half's value (DKB_FENCE_EARLY), behind that value's callbacks and before the tail's.
    int at = qhead + qn;
    while (at > qhead && queue[at - 1].fence > fence) at--;
    if (at < qhead + qn) memmove(queue + at + 1, queue + at, sizeof *queue * (size_t)(qhead + qn - at));
    queue[at] = (Pending){fence, fn, arg};
    qn++;
    // The completion thread sleeps only while nothing is issued beyond done: a callback for a later value (the replay's,
    // for the submission it records: counter reports, freed resources) becomes due through the submit, which wakes it.
    if (fence <= done) plat_cond_broadcast(&cv_work);
    plat_mutex_unlock(&st_lock);
}

static int fence_wait_impl(uint64_t value, uint64_t timeout_ns);

int vk_sync_fence_wait(uint64_t value, uint64_t timeout_ns) {
    uint64_t p0 = perf_begin();
    int cat = -1;
    uint64_t w0 = 0;
    if (fe_mode > 0 && __atomic_load_n(&done, __ATOMIC_ACQUIRE) < value) {   // DKB_FENCE_EARLY's wait line
        uint64_t F = __atomic_load_n(&fe_lastF, __ATOMIC_RELAXED), T = __atomic_load_n(&fe_lastT, __ATOMIC_RELAXED);
        cat = !F ? 3 : value <= F ? 0 : value == T ? 1 : 2;
        w0 = kern_now_ns();
    }
    int ok = fence_wait_impl(value, timeout_ns);
    if (cat >= 0) plat_inc64(&fw_n[cat]), plat_add64(&fw_ns[cat], (int64_t)(kern_now_ns() - w0));
    perf_end(PERF_FENCE, p0);
    perf_gpu_wait(p0);
    return ok;
}

static int fence_wait_impl(uint64_t value, uint64_t timeout_ns) {
    vk_sync_start();
    plat_mutex_lock(&st_lock);
    int ok;
    if (value > issued && value > reserved) {
        ok = 0;   // never submitted nor queued: never reached (as in the null back end)
    } else {
        uint64_t t0 = kern_now_ns();
        while (done < value) {
            if (timeout_ns < (1ull << 62)) {
                uint64_t el = kern_now_ns() - t0;
                if (el >= timeout_ns) break;
                plat_cond_wait_ns(&cv_done, &st_lock, timeout_ns - el);
            } else {
                plat_cond_wait(&cv_done, &st_lock);
            }
        }
        ok = done >= value;
        // A wait of a second or more that runs out (#575: the main thread sat 5 s in nvnSyncWait) is logged with the
        // fence values, to tell a fence the GPU never finished from one that was queued and never submitted.
        if (!ok && timeout_ns >= 1000000000ull)
            rt_log("vk: fence wait for %llu timed out after %.1f s (done %llu, issued %llu, reserved %llu)",
                   (unsigned long long)value, (kern_now_ns() - t0) / 1e9, (unsigned long long)done,
                   (unsigned long long)issued, (unsigned long long)reserved);
    }
    plat_mutex_unlock(&st_lock);
    return ok;
}

uint64_t vk_sync_fence_done(void) { return __atomic_load_n(&done, __ATOMIC_ACQUIRE); }

uint64_t vk_sync_issued(void) { return __atomic_load_n(&issued, __ATOMIC_ACQUIRE); }

void vk_sync_finish(void) {
    vk_sync_start();
    vk_sync_fence_wait(__atomic_load_n(&issued, __ATOMIC_ACQUIRE), UINT64_MAX);
    vk_upload_flush(1);
}

void vk_sync_shutdown(void) {
    plat_mutex_lock(&start_lock);
    if (started) {
        vk_sync_finish();
        plat_mutex_lock(&st_lock);
        stop = 1;
        plat_cond_broadcast(&cv_work);
        plat_mutex_unlock(&st_lock);
        plat_thread_join(completion_thread);
        completion_thread = NULL;
        plat_mutex_lock(&st_lock);
        qhead = qn = 0;   // callbacks of values never submitted
        plat_mutex_unlock(&st_lock);
        plat_mutex_lock(&sub_lock);
        VkCtx *c = vk_ctx();
        if (c && cmd_pool) vkDestroyCommandPool(c->device, cmd_pool, NULL);
        perf_gpu_stats = NULL;
        if (c && ts_pool) vkDestroyQueryPool(c->device, ts_pool, NULL);
        ts_pool = VK_NULL_HANDLE;
        if (c && mk_pool) vkDestroyQueryPool(c->device, mk_pool, NULL);   // DKB_PASS_GPU marks
        mk_pool = VK_NULL_HANDLE;
        ts_state = 0;
        ts_last_end = 0;
        memset((void *)ts_busy, 0, sizeof ts_busy);
        cmd_pool = VK_NULL_HANDLE;
        free(slots);
        slots = NULL;
        nslots = 0;
        plat_mutex_unlock(&sub_lock);
        __atomic_store_n(&started, 0, __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&start_lock);
}
