#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>

void bilinear_interpolation(unsigned char* input, int inW, int inH, unsigned char* output, int outW, int outH) {
    float x_ratio = (float)(inW - 1) / (outW - 1);
    float y_ratio = (float)(inH - 1) / (outH - 1);

    for (int i = 0; i < outH; i++) {
        for (int j = 0; j < outW; j++) {
            int x = (int)(x_ratio * j);
            int y = (int)(y_ratio * i);
            float dx = (x_ratio * j) - x;
            float dy = (y_ratio * i) - y;

            int next_x = (x + 1 < inW) ? x + 1 : x;
            int next_y = (y + 1 < inH) ? y + 1 : y;

            unsigned char p1 = input[y * inW + x];
            unsigned char p2 = input[y * inW + next_x];
            unsigned char p3 = input[next_y * inW + x];
            unsigned char p4 = input[next_y * inW + next_x];

            float val = (1 - dx) * (1 - dy) * p1 + dx * (1 - dy) * p2 +
                (1 - dx) * dy * p3 + dx * dy * p4;

            output[i * outW + j] = (unsigned char)val;
        }
    }
}

int main() {
    int w1 = 512, h1 = 512;
    int w2 = 1023, h2 = 1023;
    int w3 = 2045, h3 = 2045;

    unsigned char* img512 = (unsigned char*)malloc(w1 * h1);
    unsigned char* img1023 = (unsigned char*)malloc(w2 * h2);
    unsigned char* img2045 = (unsigned char*)malloc(w3 * h3);

    FILE* fp = fopen("Lena.raw", "rb");
    if (!fp) {
        printf("Error: Cannot find 'Lena.raw'!\n");
        return -1;
    }
    fread(img512, 1, w1 * h1, fp);
    fclose(fp);

    printf("Processing Stage 1: 512x512 -> 1023x1023...\n");
    bilinear_interpolation(img512, w1, h1, img1023, w2, h2);
    fp = fopen("Lena_1023.raw", "wb");
    if (fp) { fwrite(img1023, 1, w2 * h2, fp); fclose(fp); }

    printf("Processing Stage 2: 1023x1023 -> 2045x2045...\n");
    bilinear_interpolation(img1023, w2, h2, img2045, w3, h3);
    fp = fopen("Lena_2045.raw", "wb");
    if (fp) { fwrite(img2045, 1, w3 * h3, fp); fclose(fp); }

    printf("Task 2-4 Success: Files 'Lena_1023.raw' and 'Lena_2045.raw' are generated.\n");

    free(img512); free(img1023); free(img2045);
    return 0;
}