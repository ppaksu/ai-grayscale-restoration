#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define WIDTH  1101
#define HEIGHT 1081

int main() {
    long size = WIDTH * HEIGHT;
    unsigned char* inputImg = (unsigned char*)malloc(size);
    unsigned char* outputImg = (unsigned char*)malloc(size);

    FILE* fp = fopen("publicSquare.raw", "rb");
    if (fp == NULL) {
        printf("Error: Cannot find 'Public Square.raw'!\n");
        free(inputImg); free(outputImg);
        return -1;
    }
    fread(inputImg, 1, size, fp);
    fclose(fp);

    double hist[256] = { 0 }, cdf[256] = { 0 };
    for (long i = 0; i < size; i++) hist[inputImg[i]]++;

    cdf[0] = hist[0] / (double)size;
    for (int i = 1; i < 256; i++) {
        cdf[i] = cdf[i - 1] + (hist[i] / (double)size);
    }

    double target_cdf[256] = { 0 };
    for (int i = 0; i < 256; i++) {
        target_cdf[i] = (double)(i * i) / (255.0 * 255.0);
    }

    unsigned char LUT[256];
    for (int i = 0; i < 256; i++) {
        int best_j = 0;
        double min_diff = 1e9;
        for (int j = 0; j < 256; j++) {
            double diff = fabs(cdf[i] - target_cdf[j]);
            if (diff < min_diff) {
                min_diff = diff;
                best_j = j;
            }
        }
        LUT[i] = (unsigned char)best_j;
    }

    for (long i = 0; i < size; i++) outputImg[i] = LUT[inputImg[i]];

    fp = fopen("Public_Square_Specified.raw", "wb");
    if (fp != NULL) {
        fwrite(outputImg, 1, size, fp);
        fclose(fp);
        printf("Task 2-1 Complete: 'Public_Square_Specified.raw' has been saved.\n");
    }

    free(inputImg); free(outputImg);
    return 0;
}