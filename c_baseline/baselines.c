#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000.0 * (double)t.tv_sec + (double)t.tv_nsec / 1e6;
}

static int parse_positive(const char *s, const char *label) {
    char *end = NULL;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (errno || !end || *end || n <= 0 || n > 100000) {
        fprintf(stderr, "invalid %s: %s\n", label, s);
        exit(2);
    }
    return (int)n;
}

static unsigned char *read_raw(const char *path, size_t size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    if (fseek(f, 0, SEEK_END) || ftell(f) != (long)size || fseek(f, 0, SEEK_SET)) {
        fprintf(stderr, "RAW size mismatch: %s (expected %zu bytes)\n", path, size);
        fclose(f); exit(2);
    }
    unsigned char *a = malloc(size);
    if (!a || fread(a, 1, size, f) != size) {
        fprintf(stderr, "cannot read %s\n", path);
        fclose(f); free(a); exit(2);
    }
    fclose(f);
    return a;
}

static void write_raw(const char *path, const unsigned char *a, size_t size) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(a, 1, size, f) != size || fclose(f)) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(2);
    }
}

static unsigned char clamp_u8(double x) {
    if (x <= 0) return 0;
    if (x >= 255) return 255;
    return (unsigned char)lround(x);
}

/* Original task 2-1: target CDF F(i)=(i/255)^2. */
static void histogram_specification(const unsigned char *in, unsigned char *out, size_t n) {
    uint64_t hist[256] = {0};
    for (size_t i = 0; i < n; ++i) hist[in[i]]++;
    double cumulative = 0.0;
    unsigned char lut[256];
    for (int i = 0; i < 256; ++i) {
        cumulative += (double)hist[i] / (double)n;
        double best = INFINITY;
        int best_j = 0;
        for (int j = 0; j < 256; ++j) {
            double target = (double)j * (double)j / (255.0 * 255.0);
            double diff = fabs(cumulative - target);
            if (diff < best) { best = diff; best_j = j; }
        }
        lut[i] = (unsigned char)best_j;
    }
    for (size_t i = 0; i < n; ++i) out[i] = lut[in[i]];
}

/* Task 2-2: integral-image 21x21 mean, with the unchanged input at the border. */
static void mean_filter(const unsigned char *in, unsigned char *out, int w, int h, int k) {
    size_t n = (size_t)w * h;
    memcpy(out, in, n);
    if (w < k || h < k) return;
    size_t stride = (size_t)w + 1;
    uint64_t *integral = calloc(stride * ((size_t)h + 1), sizeof(uint64_t));
    if (!integral) { fprintf(stderr, "out of memory\n"); exit(2); }
    for (int y = 1; y <= h; ++y) {
        uint64_t row = 0;
        for (int x = 1; x <= w; ++x) {
            row += in[(size_t)(y - 1) * w + (x - 1)];
            integral[(size_t)y * stride + x] = integral[(size_t)(y - 1) * stride + x] + row;
        }
    }
    int r = k / 2;
    for (int y = r; y < h - r; ++y) {
        for (int x = r; x < w - r; ++x) {
            int x0 = x - r, y0 = y - r, x1 = x + r + 1, y1 = y + r + 1;
            uint64_t sum = integral[(size_t)y1 * stride + x1]
                         - integral[(size_t)y0 * stride + x1]
                         - integral[(size_t)y1 * stride + x0]
                         + integral[(size_t)y0 * stride + x0];
            out[(size_t)y * w + x] = (unsigned char)(sum / (uint64_t)(k * k));
        }
    }
    free(integral);
}

/* Task 2-3: 5x5 unsharp, lambda 0.3; edge windows use valid pixels. */
static void unsharp(const unsigned char *in, unsigned char *out, int w, int h) {
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int sum = 0, count = 0;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    int xx = x + dx, yy = y + dy;
                    if (xx >= 0 && xx < w && yy >= 0 && yy < h) {
                        sum += in[(size_t)yy * w + xx]; ++count;
                    }
                }
            double pixel = in[(size_t)y * w + x];
            out[(size_t)y * w + x] = clamp_u8(pixel + 0.3 * (pixel - (double)sum / count));
        }
    }
}

/* Task 2-4: one-step x4 bilinear resize with pixel-center coordinates. */
static void bilinear_x4(const unsigned char *in, unsigned char *out, int w, int h) {
    int ow = 4 * w, oh = 4 * h;
    for (int y = 0; y < oh; ++y) {
        double fy = ((double)y + 0.5) / 4.0 - 0.5;
        if (fy < 0) fy = 0;
        if (fy > h - 1) fy = h - 1;
        int y0 = (int)fy, y1 = y0 + 1 < h ? y0 + 1 : y0;
        double dy = fy - y0;
        for (int x = 0; x < ow; ++x) {
            double fx = ((double)x + 0.5) / 4.0 - 0.5;
            if (fx < 0) fx = 0;
            if (fx > w - 1) fx = w - 1;
            int x0 = (int)fx, x1 = x0 + 1 < w ? x0 + 1 : x0;
            double dx = fx - x0;
            double top = (1.0 - dx) * in[(size_t)y0 * w + x0] + dx * in[(size_t)y0 * w + x1];
            double bottom = (1.0 - dx) * in[(size_t)y1 * w + x0] + dx * in[(size_t)y1 * w + x1];
            out[(size_t)y * ow + x] = clamp_u8((1.0 - dy) * top + dy * bottom);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: %s <hist|mean|unsharp|bilinear> <input.raw> <width> <height> <output.raw> [mean_window]\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    int w = parse_positive(argv[3], "width"), h = parse_positive(argv[4], "height");
    size_t n = (size_t)w * h;
    int resize = strcmp(mode, "bilinear") == 0;
    size_t out_n = resize ? 16 * n : n;
    unsigned char *in = read_raw(argv[2], n), *out = malloc(out_n);
    if (!out) { fprintf(stderr, "out of memory\n"); free(in); return 2; }
    double start = now_ms();
    if (!strcmp(mode, "hist")) histogram_specification(in, out, n);
    else if (!strcmp(mode, "mean")) {
        int k = argc == 7 ? parse_positive(argv[6], "mean_window") : 21;
        if (!(k & 1)) { fprintf(stderr, "mean_window must be odd\n"); return 2; }
        mean_filter(in, out, w, h, k);
    } else if (!strcmp(mode, "unsharp")) unsharp(in, out, w, h);
    else if (resize) bilinear_x4(in, out, w, h);
    else { fprintf(stderr, "unknown mode: %s\n", mode); free(in); free(out); return 2; }
    double elapsed = now_ms() - start;
    write_raw(argv[5], out, out_n);
    printf("{\"mode\":\"%s\",\"width\":%d,\"height\":%d,\"out_width\":%d,\"out_height\":%d,\"processing_ms\":%.3f}\n",
           mode, w, h, resize ? 4*w : w, resize ? 4*h : h, elapsed);
    free(in); free(out);
    return 0;
}
