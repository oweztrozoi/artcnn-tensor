// plrun: one picture through mpv user shaders with libplacebo, without a window. Used by the tests.
//
//   cc -O2 -o plrun plrun.c $(pkg-config --cflags --libs libplacebo vulkan) -lm
//   plrun -i IN.yuv -s 1920x1080 [options] SHADER.glsl ...
//     -i FILE   planes Y, Cb, Cr, 16 bits a sample, little endian. More pictures than one: they are taken in turn (with -T only two)
//     -s WxH    size of the luma plane;   -c 420|444  chroma (default 420);   -b N  bits (default 8);   -f  full range
//     -t WxH    size of the target (default: twice the picture)
//     -n N      how often (default 1)
//     -r FILE   raw floats: what the last shader left behind (4 channels), of the last run
//     -g FILE   raw floats: what the first shader was given, before NAME_mul
//     -k STAGE  luma or native: where -r and -g look (default luma)
//     -d NAME   Vulkan device;   -v  log everything;   -T  times of every pass, median over the runs, one after the other without a rest
//     -C FILE   keep the compiled programs in FILE and take them from there
//     -N        do not switch cooperative matrices on. (A driver may calculate with them all the same: no stand-in for a card without them)
// Prints one line for each run: a hash of the result. "times" needs -n of 20 or more to mean something. Passes with the same
// text share a clock: for them only the whole picture is right.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <libplacebo/cache.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/renderer.h>
#include <libplacebo/shaders/custom.h>
#include <libplacebo/shaders/sampling.h>
#include <libplacebo/vulkan.h>

#define MAXPASS 64
#define MAXRUN 4096
static int verbose, times, errors;
struct pass { char name[128]; double ms[MAXRUN]; int n; } passes[MAXPASS];
static int num_passes;

static void on_log(void *priv, enum pl_log_level level, const char *msg)
{
    if (level <= PL_LOG_ERR) errors++;
    if (level <= PL_LOG_ERR || verbose) fprintf(stderr, "[%d] %s\n", level, msg);
}

static void on_pass(void *priv, const struct pl_render_info *info)
{
    const struct pl_dispatch_info *d = info->pass;
    if (!d->num_samples) return;
    char name[128]; snprintf(name, sizeof(name), "%02d %s", info->index + 100 * info->stage, d->shader->description);
    int i = 0;
    while (i < num_passes && strcmp(passes[i].name, name)) i++;
    if (i == num_passes) { if (i == MAXPASS) return; strcpy(passes[num_passes++].name, name); }
    if (passes[i].n < MAXRUN) passes[i].ms[passes[i].n++] = d->last / 1e6;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static int up(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }

// A hook that keeps a copy of the picture as it is at this place
struct look { int w, h; float mul; float *data; };
static struct pl_hook_res look(void *priv, const struct pl_hook_params *p)
{
    struct look *l = priv;
    struct pl_hook_res none = { .output = PL_HOOK_SIG_NONE };
    pl_tex t = p->tex;
    pl_fmt f = pl_find_named_fmt(p->gpu, "rgba32f");
    pl_tex c = pl_tex_create(p->gpu, pl_tex_params(.w = t->params.w, .h = t->params.h, .format = f, .renderable = true, .host_readable = true));
    pl_shader sh = pl_dispatch_begin(p->dispatch);
    if (!c || !pl_shader_sample_nearest(sh, pl_sample_src(.tex = t)) || !pl_dispatch_finish(p->dispatch, pl_dispatch_params(.shader = &sh, .target = c))) {
        fprintf(stderr, "copy failed\n"); exit(1);
    }
    l->w = t->params.w; l->h = t->params.h;
    struct pl_color_repr r = p->repr;
    l->mul = pl_color_repr_normalize(&r);
    l->data = realloc(l->data, (size_t) l->w * l->h * 16);
    if (!pl_tex_download(p->gpu, pl_tex_transfer_params(.tex = c, .ptr = l->data))) exit(1);
    pl_tex_destroy(p->gpu, &c);
    return none;
}

static void save(const char *name, const struct look *l)
{
    FILE *f = fopen(name, "wb");
    if (!f || !l->data) { fprintf(stderr, "%s: nothing to write\n", name); exit(1); }
    fwrite(l->data, 16, (size_t) l->w * l->h, f); fclose(f);
}

int main(int argc, char **argv)
{
    const char *in = 0, *out = 0, *given = 0, *device = 0, *store = 0, *names[16]; int shaders = 0;
    int w = 0, h = 0, tw = 0, th = 0, chroma = 420, bits = 8, full = 0, n = 1, native = 0, coop = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-') { names[shaders++] = a; continue; }
        switch (a[1]) {
        case 'i': in = argv[++i]; break;
        case 's': sscanf(argv[++i], "%dx%d", &w, &h); break;
        case 't': sscanf(argv[++i], "%dx%d", &tw, &th); break;
        case 'c': chroma = atoi(argv[++i]); break;
        case 'b': bits = atoi(argv[++i]); break;
        case 'f': full = 1; break;
        case 'n': n = atoi(argv[++i]); break;
        case 'r': out = argv[++i]; break;
        case 'g': given = argv[++i]; break;
        case 'k': native = argv[++i][0] == 'n'; break;
        case 'd': device = argv[++i]; break;
        case 'v': verbose = 1; break;
        case 'T': times = 1; break;
        case 'N': coop = 0; break;
        case 'C': store = argv[++i]; break;
        default: fprintf(stderr, "%s?\n", a); return 2;
        }
    }
    if (!in || w < 1 || h < 1) { fprintf(stderr, "plrun -i IN -s WxH [..] SHADER..\n"); return 2; }
    if (!tw) tw = 2 * w, th = 2 * h;

    pl_log log = pl_log_create(PL_API_VER, pl_log_params(.log_cb = on_log, .log_level = verbose ? PL_LOG_TRACE : PL_LOG_WARN));
    // What mpv asks for beyond libplacebo's own list
    const char *ext[] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = true };
    VkPhysicalDeviceVulkan11Features v11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &cm, .storageBuffer16BitAccess = true };
    VkPhysicalDeviceFeatures2 features = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11 };
    pl_vulkan vk = pl_vulkan_create(log, pl_vulkan_params(.device_name = device, .allow_software = true,
        .opt_extensions = ext, .num_opt_extensions = coop, .features = coop ? &features : NULL));
    if (!vk) return 1;
    pl_gpu gpu = vk->gpu;
    pl_cache cache = store ? pl_cache_create(pl_cache_params(.log = log)) : NULL;
    if (store) {
        FILE *f = fopen(store, "rb");
        if (f) { pl_cache_load_file(cache, f); fclose(f); }
        pl_gpu_set_cache(gpu, cache);
    }

    struct look before = {0}, after = {0};
    enum pl_hook_stage stage = native ? PL_HOOK_NATIVE : PL_HOOK_LUMA_INPUT;
    struct pl_hook first = { .stages = stage, .input = PL_HOOK_SIG_TEX, .priv = &before, .hook = look, .signature = 1 };
    struct pl_hook last = { .stages = stage, .input = PL_HOOK_SIG_TEX, .priv = &after, .hook = look, .signature = 2 };
    const struct pl_hook *hooks[18]; int nh = 0;
    if (given) hooks[nh++] = &first;
    for (int i = 0; i < shaders; i++) {
        FILE *f = fopen(names[i], "rb"); if (!f) { perror(names[i]); return 1; }
        fseek(f, 0, SEEK_END); long len = ftell(f); rewind(f);
        char *text = malloc(len + 1); len = fread(text, 1, len, f); text[len] = 0; fclose(f);
        if (!(hooks[nh++] = pl_mpv_user_shader_parse(gpu, text, len))) { fprintf(stderr, "%s: refused\n", names[i]); return 1; }
        free(text);
    }
    if (!times || out) hooks[nh++] = &last;

    int cw = chroma == 420 ? (w + 1) / 2 : w, ch = chroma == 420 ? (h + 1) / 2 : h;
    size_t one = ((size_t) w * h + 2 * (size_t) cw * ch) * 2;
    FILE *f = fopen(in, "rb"); if (!f) { perror(in); return 1; }
    fseek(f, 0, SEEK_END); int pictures = ftell(f) / one; rewind(f);
    if (!pictures) { fprintf(stderr, "%s: too short\n", in); return 1; }
    uint16_t *data = malloc(one * pictures);
    if (fread(data, one, pictures, f) != pictures) return 1;
    fclose(f);

    pl_tex planes[2][3] = {0}, target = pl_tex_create(gpu, pl_tex_params(.w = tw, .h = th, .format = pl_find_named_fmt(gpu, "rgba16f"), .renderable = true, .storable = true, .blit_dst = true));
    pl_renderer rr = pl_renderer_create(log, gpu);
    uint8_t *bytes = malloc((size_t) w * h);
    static double whole[MAXRUN]; double began = 0;
    for (int run = 0; run < n; run++) {
        const uint16_t *src = (const uint16_t *) ((char *) data + one * (run % pictures));
        struct pl_frame image = { .num_planes = 3, .color = pl_color_space_bt709,
            .repr = { .sys = PL_COLOR_SYSTEM_BT_709, .levels = full ? PL_COLOR_LEVELS_FULL : PL_COLOR_LEVELS_LIMITED,
                      .bits = { .sample_depth = bits > 8 ? 16 : 8, .color_depth = bits } } };
        const int kept = times ? run % pictures & 1 : 0;       // for times two pictures stay on the card and are shown in turn
        for (int p = 0; p < 3; p++) {
            pl_tex *plane = &planes[kept][p];
            int W = p ? cw : w, H = p ? ch : h;
            const void *ptr = src;
            if (times && *plane) { image.planes[p] = (struct pl_plane) { .texture = *plane, .components = 1, .component_mapping = { p } }; continue; }
            if (bits <= 8) { for (int i = 0; i < W * H; i++) bytes[i] = src[i]; ptr = bytes; }
            if (!pl_tex_recreate(gpu, plane, pl_tex_params(.w = W, .h = H, .format = pl_find_named_fmt(gpu, bits > 8 ? "r16" : "r8"), .sampleable = true, .host_writable = true, .blit_src = true))) return 1;
            if (!pl_tex_upload(gpu, pl_tex_transfer_params(.tex = *plane, .ptr = (void *) ptr))) return 1;
            image.planes[p] = (struct pl_plane) { .texture = *plane, .components = 1, .component_mapping = { p } };
            src += (size_t) W * H;
        }
        if (chroma == 420) pl_frame_set_chroma_location(&image, PL_CHROMA_LEFT);
        struct pl_frame to = { .num_planes = 1, .color = pl_color_space_bt709, .repr = pl_color_repr_rgb,
            .planes = {{ .texture = target, .components = 4, .component_mapping = { 0, 1, 2, 3 } }} };
        struct pl_render_params par = pl_render_fast_params;
        par.hooks = hooks; par.num_hooks = nh;
        if (times) par.info_callback = on_pass;
        if (!pl_render_image(rr, &image, &to, &par)) { fprintf(stderr, "render failed\n"); return 1; }
        pl_gpu_finish(gpu);
        if (run && run < MAXRUN) whole[run - 1] = now() - began;
        began = now();
        struct pl_render_errors e = pl_renderer_get_errors(rr);
        if (e.errors) { printf("run %d: renderer errors 0x%x, hooks disabled: %d\n", run, e.errors, e.num_disabled_hooks); if (times) return 3; }
        if (after.data && !times) {
            uint64_t k = 1469598103934665603u; const uint32_t *x = (const uint32_t *) after.data;
            for (size_t i = 0; i < (size_t) after.w * after.h * 4; i++) k = (k ^ x[i]) * 1099511628211u;
            printf("run %d: %dx%d hash %016llx\n", run, after.w, after.h, (unsigned long long) k);
        }
    }
    if (out) save(out, &after);
    if (given) { save(given, &before); printf("given %dx%d mul %.9g\n", before.w, before.h, before.mul); }
    double sum = 0;
    for (int i = 0; i < num_passes; i++) {
        struct pass *p = &passes[i];
        qsort(p->ms, p->n, sizeof(double), up);
        printf("%7.3f ms  (%.3f .. %.3f)  %s\n", p->ms[p->n / 2], p->ms[0], p->ms[p->n - 1], p->name);
        sum += p->ms[p->n / 2];
    }
    if (times && n > 1) {
        int k = n - 1 < MAXRUN ? n - 1 : MAXRUN; qsort(whole, k, sizeof(double), up);
        printf("sum of the medians %.2f ms, whole picture %.2f ms (5%% %.2f, 95%% %.2f)\n", sum, whole[k / 2], whole[k / 20], whole[k - 1 - k / 20]);
    }
    if (store) { FILE *f = fopen(store, "wb"); if (f) { pl_cache_save_file(cache, f); fclose(f); } }
    for (int i = 0; i < 6; i++) pl_tex_destroy(gpu, &planes[i / 3][i % 3]);
    pl_tex_destroy(gpu, &target);
    pl_renderer_destroy(&rr);
    for (int i = 0; i < nh; i++) if (hooks[i] != &first && hooks[i] != &last) pl_mpv_user_shader_destroy(&hooks[i]);
    pl_vulkan_destroy(&vk);
    pl_cache_destroy(&cache);
    pl_log_destroy(&log);
    return errors ? 3 : 0;
}
