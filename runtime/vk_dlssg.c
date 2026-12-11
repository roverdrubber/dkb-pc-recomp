// SPDX-License-Identifier: GPL-3.0-or-later
// DLSS Frame Generation (frame_gen_by = dlss, experimental, NVIDIA RTX 40 and later, Windows and Linux builds): the
// made frame of frame generation at 2x (vk_framegen.c) from NVIDIA's frame generation instead of the built-in
// interpolation or AMD's (vk_fsr3fi.c). It takes the same inputs as AMD's: the frame as shown (the history image of
// vk_framegen.c), the scene's depth and camera motion from the temporal upscaler (vk_dlss.c vk_temporal_inputs, handed
// over by vk_fsr3fi_note and vk_fsr3fi_take), and the frame without its HUD where vk_framegen.c made one. NVIDIA's feature
// keeps the frame before itself, so each call makes the frame between the last one it was given and this one; a frame
// it was not given (a skip, a gap in the noted inputs) starts its history again (Reset).
//
// NGX is vk_dlss.c's (vk_ngx.h): one instance on the device for DLSS and this, the core loaded before the instance when
// either was chosen at start (vk_ngx_wanted). The model (nvngx_dlssg.dll on Windows, libnvidia-ngx-dlssg.so.<version>
// on Linux) sits next to the executable, where NGX looks for it. RTX 40 GPUs make one frame between two (2x); NGX's
// DLSSG.MultiFrameCountMax says 1 there, so only 2x uses it. Checked on Linux with an RTX 4060 Laptop GPU, driver
// 595.99.02, and libnvidia-ngx-dlssg.so.310.9.16 (docs/dkb-framegen.md).
//
// The parameter names and their meaning are those of NVIDIA's DLSS SDK 310.9 (nvsdk_ngx_defs_dlssg.h,
// nvsdk_ngx_params_dlssg.h, nvsdk_ngx_helpers_dlssg_vk.h); no NVIDIA header is used. Its matrices are row-major for
// row vectors (v * M, as Direct3D's); the game's are row-major for column vectors (M * v), so each goes over transposed.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk.h"

#if defined(_WIN32) || defined(__linux__)
#include "vk_ngx.h"

static struct {
    int failed;            // a failure: the built-in interpolation from then on (this run)
    int ready;             // NGX up, the model there and the feature available
    NgxParam *p;           // this feature's own parameter object
    NgxHandle *h;          // the feature, made for w x h of format
    uint32_t w, h_;
    VkFormat format;
    uint64_t last_seq;     // the noted inputs' sequence of the last frame given (VkFiInputs.sequence)
    uint64_t frame_id;     // DLSSG.BackbufferFrameID
    uint64_t made, resets, with_hudless;
    int said_restart;
} G;

static int fail(const char *why) {
    if (!G.failed) rt_log("dlssg: %s; frame generation goes on with the built-in interpolation", why);
    G.failed = 1;
    return 0;
}

int vk_dlssg_model_path(char *out, size_t cap) { return vk_ngx_model_path("dlssg", out, cap); }

int vk_dlssg_wanted(void) {
    if (G.failed || strcmp(cfg_value("DKB_FRAME_GEN_BY"), "dlss")) return 0;
    if (!vk_ngx_wanted()) {   // chosen while the game runs: NGX's extensions were not asked for at start
        if (!G.said_restart++)
            rt_log("dlssg: frame_gen_by = dlss takes effect at the next start (NGX's Vulkan extensions are asked for "
                   "when the device is made); the built-in interpolation makes the frames until then");
        return 0;
    }
    return 1;
}

// Once: the model, NGX and the feature's availability on this GPU.
static int ready(void) {
    if (G.ready) return 1;
    char path[1280] = "the executable's folder, which is unknown";
    if (!vk_dlssg_model_path(path, sizeof path)) {
        char why[1400];
        snprintf(why, sizeof why, "the DLSS Frame Generation model is not next to the executable (looked for %s, "
                                  "docs/dkb-framegen.md)", path);
        return fail(why);
    }
    char why[240];
    if (!vk_ngx_core(why, sizeof why)) return fail(why);
    if (!vk_ngx_cap("FrameGeneration.Available")) {
        snprintf(why, sizeof why, "NGX lists no DLSS Frame Generation for this GPU (it needs an RTX 40 or later; newer "
                                  "driver needed: %d)", vk_ngx_cap("FrameGeneration.NeedsUpdatedDriver"));
        return fail(why);
    }
    G.p = vk_ngx_params();
    if (!G.p) return fail("NGX gave no parameter object");
    rt_log("dlssg: DLSS Frame Generation ready (%s)", path);
    G.ready = 1;
    return 1;
}

// The feature for frames of w x h in format, made again for another size or format. The caller waited for the frame
// generation command buffer's last submission (vk_framegen.c record), the only one that used the old feature.
static int feature(VkCommandBuffer cb, uint32_t w, uint32_t h, VkFormat format) {
    if (G.h && G.w == w && G.h_ == h && G.format == format) return 1;
    vk_ngx_release(G.h);
    G.h = NULL;
    vk_ngx_set_u(G.p, "CreationNodeMask", 1);
    vk_ngx_set_u(G.p, "VisibilityNodeMask", 1);
    vk_ngx_set_u(G.p, "Width", w);
    vk_ngx_set_u(G.p, "Height", h);
    vk_ngx_set_u(G.p, "DLSSG.Width", w);
    vk_ngx_set_u(G.p, "DLSSG.Height", h);
    vk_ngx_set_u(G.p, "DLSSG.BackbufferFormat", (unsigned)format);
    vk_ngx_set_u(G.p, "DLSSG.DynamicResolution", 1);   // the game's 3D size, and so depth and motion, moves with load
    NgxResult r = vk_ngx_create(cb, NGX_FEATURE_FRAME_GENERATION, G.p, &G.h);
    if (NGX_FAILED(r) || !G.h) {
        char why[96];
        snprintf(why, sizeof why, "creating DLSS Frame Generation for %ux%u failed (%#x)", w, h, r);
        G.h = NULL;
        return fail(why);
    }
    G.w = w, G.h_ = h, G.format = format;
    rt_log("dlssg: DLSS Frame Generation made for %ux%u frames (format %d)", w, h, (int)format);
    return 1;
}

// o = transpose(m), both 4x4 row-major: the game's column-vector matrix as NVIDIA's row-vector one.
static void transpose(const float m[16], float o[16]) {
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) o[c * 4 + r] = m[r * 4 + c];
}

// Inverse of a row-major 4x4 matrix (Gauss-Jordan with partial pivoting, in double as vk_dlss.c inv4); 0 when singular.
static int inverse(const float m[16], float o[16]) {
    double a[4][8];
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 8; k++) a[r][k] = k < 4 ? m[r * 4 + k] : (k - 4 == r);
    for (int col = 0; col < 4; col++) {
        int piv = col;
        for (int r = col + 1; r < 4; r++)
            if (fabs(a[r][col]) > fabs(a[piv][col])) piv = r;
        if (fabs(a[piv][col]) < 1e-300) return 0;
        for (int k = 0; k < 8; k++) { double t = a[col][k]; a[col][k] = a[piv][k]; a[piv][k] = t; }
        double dv = a[col][col];
        for (int k = 0; k < 8; k++) a[col][k] /= dv;
        for (int r = 0; r < 4; r++)
            if (r != col) {
                double f = a[r][col];
                for (int k = 0; k < 8; k++) a[r][k] -= f * a[col][k];
            }
    }
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) o[r * 4 + k] = (float)a[r][k + 4];
    return 1;
}

// The near and far planes of an OpenGL projection (row-major, p[10] = (f + n) / (n - f), p[11] = 2fn / (n - f)); the
// game's (near 1, far 5000: vk_dlss.c CAM_BLOCK) where it is not one.
static void near_far(const float *P, float *n, float *f) {
    *n = 1.0f, *f = 5000.0f;
    if (fabsf(P[10] - 1.0f) > 1e-6f && fabsf(P[10] + 1.0f) > 1e-6f) *n = P[11] / (P[10] - 1.0f), *f = P[11] / (P[10] + 1.0f);
}

// The camera matrices and scalars of the frame, all without jitter (the game's own: vk_dlss.c notes them, and the
// jitter is a viewport offset of ours). NGX reads the matrices at the evaluation, so they live here.
static struct { float view_to_clip[16], clip_to_view[16], clip_to_prev[16], prev_to_clip[16], lens[16]; } M;

static void camera(NgxParam *p, const VkFiInputs *in, int reset) {
    static const float id[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float t[16];
    transpose(in->proj, M.view_to_clip);
    if (inverse(in->proj, t)) transpose(t, M.clip_to_view);
    else memcpy(M.clip_to_view, id, sizeof id);
    if (!reset && inverse(in->clip_to_prev, t)) {
        transpose(in->clip_to_prev, M.clip_to_prev);
        transpose(t, M.prev_to_clip);
    } else {
        memcpy(M.clip_to_prev, id, sizeof id), memcpy(M.prev_to_clip, id, sizeof id);
    }
    memcpy(M.lens, id, sizeof id);
    vk_ngx_set_ptr(p, "DLSSG.CameraViewToClip", M.view_to_clip);
    vk_ngx_set_ptr(p, "DLSSG.ClipToCameraView", M.clip_to_view);
    vk_ngx_set_ptr(p, "DLSSG.ClipToLensClip", M.lens);
    vk_ngx_set_ptr(p, "DLSSG.ClipToPrevClip", M.clip_to_prev);
    vk_ngx_set_ptr(p, "DLSSG.PrevClipToClip", M.prev_to_clip);
    // p[5] = cot(fov_y / 2) and p[0] = p[5] / aspect in an OpenGL projection
    const float *P = in->proj;
    float n, f;
    near_far(P, &n, &f);
    vk_ngx_set_f(p, "DLSSG.CameraNear", n);
    vk_ngx_set_f(p, "DLSSG.CameraFar", f);
    vk_ngx_set_f(p, "DLSSG.CameraFOV", P[5] > 0.0f ? 2.0f * atanf(1.0f / P[5]) : 1.0f);
    vk_ngx_set_f(p, "DLSSG.CameraAspectRatio", P[0] > 0.0f ? P[5] / P[0] : 16.0f / 9.0f);
    // The view matrix [R | t]: R's rows are the camera's right, up and back axes in world space (OpenGL looks down -z),
    // and its position is -R^T t (as vk_dlss.c camera_cut).
    const float *V = in->view;
    static const char *const names[4][3] = {
        {"DLSSG.CameraRightX", "DLSSG.CameraRightY", "DLSSG.CameraRightZ"},
        {"DLSSG.CameraUpX", "DLSSG.CameraUpY", "DLSSG.CameraUpZ"},
        {"DLSSG.CameraFwdX", "DLSSG.CameraFwdY", "DLSSG.CameraFwdZ"},
        {"DLSSG.CameraPosX", "DLSSG.CameraPosY", "DLSSG.CameraPosZ"}};
    for (int i = 0; i < 3; i++) {
        vk_ngx_set_f(p, names[0][i], V[i]);
        vk_ngx_set_f(p, names[1][i], V[4 + i]);
        vk_ngx_set_f(p, names[2][i], -V[8 + i]);
        vk_ngx_set_f(p, names[3][i], -(V[i] * V[3] + V[4 + i] * V[7] + V[8 + i] * V[11]));
    }
}

int vk_dlssg_generate(VkCommandBuffer cb, const VkFiInputs *in, VkImage color, VkImageView color_view, VkFormat format,
                      VkImage hudless, VkImageView hudless_view, VkImage out, VkImageView out_view, uint32_t width,
                      uint32_t height) {
    if (!vk_dlssg_wanted()) return 0;
    if (!in || !in->valid || !in->depth || !in->motion || !in->depth_image || !in->motion_image || !color || !out)
        return 0;
    if (!width || !height || !in->render_width || !in->render_height || !in->motion_width || !in->motion_height)
        return 0;
    if (format != VK_FORMAT_R8G8B8A8_UNORM && format != VK_FORMAT_B8G8R8A8_UNORM) return 0;   // SDR frames only
    if (!ready() || !feature(cb, width, height, format)) return 0;
    // A frame NVIDIA's feature was not given in between (a skip, a frame without inputs) breaks its history.
    int reset = in->reset || G.last_seq + 1 != in->sequence;
    G.last_seq = in->sequence;
    const uint32_t rw = in->render_width, rh = in->render_height;
    const VkImageSubresourceRange col = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    NgxResourceVk backbuffer = {color_view, color, col, format, width, height, 0, 0};
    NgxResourceVk output = {out_view, out, col, format, width, height, 0, 1};
    NgxResourceVk depth = {in->depth, in->depth_image, {VK_IMAGE_ASPECT_DEPTH_BIT, in->depth_level, 1, in->depth_layer, 1},
                           in->depth_format, rw, rh, 0, 0};
    NgxResourceVk motion = {in->motion, in->motion_image, col, VK_FORMAT_R16G16_SFLOAT, in->motion_width,
                            in->motion_height, 0, 0};
    NgxResourceVk scene = {hudless_view, hudless, col, VK_FORMAT_R8G8B8A8_UNORM, width, height, 0, 0};
    NgxParam *p = G.p;
    vk_ngx_set_ptr(p, "DLSSG.Backbuffer", &backbuffer);
    vk_ngx_set_ptr(p, "DLSSG.Depth", &depth);
    vk_ngx_set_ptr(p, "DLSSG.MVecs", &motion);
    vk_ngx_set_ptr(p, "DLSSG.HUDLess", hudless ? &scene : NULL);
    vk_ngx_set_ptr(p, "DLSSG.UI", NULL);
    vk_ngx_set_ptr(p, "DLSSG.UIAlpha", NULL);
    vk_ngx_set_ptr(p, "DLSSG.BidirectionalDistortionField", NULL);
    vk_ngx_set_ptr(p, "DLSSG.OutputInterpolated", &output);
    vk_ngx_set_ptr(p, "DLSSG.OutputReal", NULL);
    vk_ngx_set_ptr(p, "DLSSG.OutputDisableInterpolation", NULL);
    vk_ngx_set_u(p, "DLSSG.MultiFrameCount", 1);
    vk_ngx_set_u(p, "DLSSG.MultiFrameIndex", 1);
    camera(p, in, reset);
    // The motion: render pixels, the previous position minus this one, camera motion only and no jitter
    // (vk_dlss.c mv_pass), in the render-size corner of an image of the upscaler's output size.
    vk_ngx_set_f(p, "DLSSG.JitterOffsetX", in->jitter[0]);
    vk_ngx_set_f(p, "DLSSG.JitterOffsetY", in->jitter[1]);
    vk_ngx_set_f(p, "DLSSG.MvecScaleX", 1.0f / (float)rw);
    vk_ngx_set_f(p, "DLSSG.MvecScaleY", 1.0f / (float)rh);
    vk_ngx_set_f(p, "DLSSG.CameraPinholeOffsetX", 0.0f);
    vk_ngx_set_f(p, "DLSSG.CameraPinholeOffsetY", 0.0f);
    vk_ngx_set_u(p, "DLSSG.ColorBuffersHDR", 0);
    vk_ngx_set_u(p, "DLSSG.DepthInverted", 0);
    vk_ngx_set_u(p, "DLSSG.CameraMotionIncluded", 1);
    vk_ngx_set_u(p, "DLSSG.Reset", (unsigned)reset);
    vk_ngx_set_u(p, "DLSSG.AutomodeOverrideReset", 0);
    vk_ngx_set_u(p, "DLSSG.NotRenderingGameFrames", 0);
    vk_ngx_set_u(p, "DLSSG.OrthoProjection", 0);
    vk_ngx_set_f(p, "DLSSG.MvecInvalidValue", 0.0f);
    vk_ngx_set_u(p, "DLSSG.MvecDilated", 0);
    vk_ngx_set_u(p, "DLSSG.MenuDetectionEnabled", 0);
    vk_ngx_set_f(p, "DLSSG.MinRelativeLinearDepthObjectSeparation", 40.0f);
    static const char *const rects[][4] = {
        {"DLSSG.MVecsSubrectBaseX", "DLSSG.MVecsSubrectBaseY", "DLSSG.MVecsSubrectWidth", "DLSSG.MVecsSubrectHeight"},
        {"DLSSG.DepthSubrectBaseX", "DLSSG.DepthSubrectBaseY", "DLSSG.DepthSubrectWidth", "DLSSG.DepthSubrectHeight"},
        {"DLSSG.HUDLessSubrectBaseX", "DLSSG.HUDLessSubrectBaseY", "DLSSG.HUDLessSubrectWidth", "DLSSG.HUDLessSubrectHeight"},
        {"DLSSG.BackbufferSubrectBaseX", "DLSSG.BackbufferSubrectBaseY", "DLSSG.BackbufferSubrectWidth",
         "DLSSG.BackbufferSubrectHeight"},
        {"DLSSG.OutputInterpolatedSubrectBaseX", "DLSSG.OutputInterpolatedSubrectBaseY",
         "DLSSG.OutputInterpolatedSubrectWidth", "DLSSG.OutputInterpolatedSubrectHeight"}};
    const uint32_t sizes[][2] = {{rw, rh}, {rw, rh}, {hudless ? width : 0, hudless ? height : 0}, {width, height},
                                 {width, height}};
    for (int i = 0; i < 5; i++) {
        vk_ngx_set_u(p, rects[i][0], 0);
        vk_ngx_set_u(p, rects[i][1], 0);
        vk_ngx_set_u(p, rects[i][2], sizes[i][0]);
        vk_ngx_set_u(p, rects[i][3], sizes[i][1]);
    }
    vk_ngx_set_u(p, "DLSSG.BackbufferFrameID", (unsigned)++G.frame_id);
    NgxResult r = vk_ngx_evaluate(cb, G.h, p);
    if (NGX_FAILED(r)) {
        char why[64];
        snprintf(why, sizeof why, "evaluating DLSS Frame Generation failed (%#x)", r);
        return fail(why);
    }
    // NVIDIA's writes to the output before the present reads it; its own binds are gone for the caller's passes
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
    G.made++, G.resets += (uint64_t)reset, G.with_hudless += hudless != VK_NULL_HANDLE;
    if (G.made == 1 || G.made % 1800 == 0) {
        float n, f;
        near_far(in->proj, &n, &f);
        rt_log("dlssg: %llu frames made at %ux%u from %ux%u depth and motion, %llu history resets, %llu with the frame "
               "without its HUD; camera near %.3g far %.3g", (unsigned long long)G.made, width, height, rw, rh,
               (unsigned long long)G.resets, (unsigned long long)G.with_hudless, n, f);
    }
    return 1;
}

void vk_dlssg_release(void) {
    vk_ngx_release(G.h);
    vk_ngx_params_free(G.p);
    int failed = G.failed;
    memset(&G, 0, sizeof G);
    G.failed = failed;   // a failure stays a failure for the run
}

#else   // no NGX for this OS (macOS)

int vk_dlssg_wanted(void) { return 0; }
int vk_dlssg_generate(VkCommandBuffer cb, const VkFiInputs *in, VkImage color, VkImageView color_view, VkFormat format,
                      VkImage hudless, VkImageView hudless_view, VkImage out, VkImageView out_view, uint32_t width,
                      uint32_t height) {
    (void)cb, (void)in, (void)color, (void)color_view, (void)format, (void)hudless, (void)hudless_view, (void)out;
    (void)out_view, (void)width, (void)height;
    return 0;
}
void vk_dlssg_release(void) {}
int vk_dlssg_model_path(char *out, size_t cap) {
    if (cap) *out = 0;
    return 0;
}

#endif
