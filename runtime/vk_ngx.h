// SPDX-License-Identifier: GPL-3.0-or-later
// NVIDIA NGX as vk_dlss.c loads it (Windows and Linux), shared by DLSS Super Resolution there and DLSS Frame
// Generation (vk_dlssg.c). One NGX instance serves both: vk_ngx_core initialises it on the device once, from whichever
// thread asks first (the replay thread for DLSS, the present thread for frame generation), and the create, evaluate and
// release calls below go through one lock, since the two features record on those two threads. No NVIDIA header is
// used: the declarations carry the values of NVIDIA's DLSS SDK 310.9 (nvsdk_ngx_defs.h, nvsdk_ngx_defs_vk.h).
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "vk.h"

typedef uint32_t NgxResult;
#define NGX_FAILED(r) (((r) & 0xFFF00000u) == 0xBAD00000u)
enum { NGX_FEATURE_SUPER_SAMPLING = 1, NGX_FEATURE_FRAME_GENERATION = 11 };
typedef struct NgxParam NgxParam;
typedef struct NgxHandle NgxHandle;
typedef struct {   // NVSDK_NGX_Resource_VK holding an image view (the larger member of its union)
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    uint32_t width, height;
    uint32_t type;   // 0: image view
    uint8_t read_write;
} NgxResourceVk;

// 1 when NGX is initialised on the device (the core was loaded before the device, vk_ngx_wanted); 0 with the reason in
// why. Thread-safe; the first call does the work (a few hundred ms), later ones return at once.
int vk_ngx_core(char *why, size_t cap);
// An int capability NGX reported at initialisation ("FrameGeneration.Available"), 0 for one not asked.
int vk_ngx_cap(const char *name);
// A parameter object of the caller's own (not shared with DLSS); NULL on failure. vk_ngx_params_free gives it back.
NgxParam *vk_ngx_params(void);
void vk_ngx_params_free(NgxParam *p);
// NGX's parameter setters, through the vtable of the compiler that built the core (vk_dlss.c, the top comment).
void vk_ngx_set_ptr(NgxParam *p, const char *name, void *v);
void vk_ngx_set_u(NgxParam *p, const char *name, unsigned v);
void vk_ngx_set_i(NgxParam *p, const char *name, int v);
void vk_ngx_set_f(NgxParam *p, const char *name, float v);
// Feature calls, serialised with DLSS's: create and evaluate record into cb.
NgxResult vk_ngx_create(VkCommandBuffer cb, uint32_t feature, NgxParam *p, NgxHandle **out);
NgxResult vk_ngx_evaluate(VkCommandBuffer cb, const NgxHandle *h, const NgxParam *p);
void vk_ngx_release(NgxHandle *h);
// The model of a feature next to the executable: stem "dlss" (nvngx_dlss.dll, libnvidia-ngx-dlss.so.<version>) or
// "dlssg" (nvngx_dlssg.dll, libnvidia-ngx-dlssg.so.<version>). 1 with its path in out; 0 when it is not there, with
// the path looked for in out where the folder is known. NGX itself looks for it in the executable's folder only.
int vk_ngx_model_path(const char *stem, char *out, size_t cap);
