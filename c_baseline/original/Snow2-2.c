#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define WIDTH  3136
#define HEIGHT 2199

int main() {
    long size = (long)WIDTH * HEIGHT;
    unsigned char* input = (unsigned char*)malloc(size);
    unsigned char* output = (unsigned char*)malloc(size);

    FILE* fp = fopen("Snow.raw", "rb");
    if (!fp) {
        printf("Error: Cannot find 'Snow.raw'!\n");
        return -1;
    }
    fread(input, 1, size, fp);
    fclose(fp);

    int f_size = 21;
    int half = f_size / 2;
    clock_t start;

    printf("1. Running 2D Average Filter (21x21)...\n");
    start = clock();
    for (int y = half; y < HEIGHT - half; y++) {
        for (int x = half; x < WIDTH - half; x++) {
            int sum = 0;
            for (int fy = -half; fy <= half; fy++)
                for (int fx = -half; fx <= half; fx++)
                    sum += input[(y + fy) * WIDTH + (x + fx)];
            output[y * WIDTH + x] = (unsigned char)(sum / (f_size * f_size));
        }
    }
    printf(">> 2D Filter Time: %.2f ms\n\n", (double)(clock() - start));


    printf("2. Running 1D Separable Filter...\n");
    unsigned char* temp = (unsigned char*)calloc(size, 1);
    start = clock();
    for (int y = 0; y < HEIGHT; y++) {
        for (int x = half; x < WIDTH - half; x++) {
            int sum = 0;
            for (int fx = -half; fx <= half; fx++) sum += input[y * WIDTH + (x + fx)];
            temp[y * WIDTH + x] = (unsigned char)(sum / f_size);
        }
    }
    for (int y = half; y < HEIGHT - half; y++) {
        for (int x = 0; x < WIDTH; x++) {
            int sum = 0;
            for (int fy = -half; fy <= half; fy++) sum += temp[(y + fy) * WIDTH + x];
            output[y * WIDTH + x] = (unsigned char)(sum / f_size);
        }
    }
    printf(">> 1D Separable Time: %.2f ms\n\n", (double)(clock() - start));
    free(temp);

    printf("3 & 4. Running Integral Image Filtering...\n");
    long long* integral = (long long*)malloc(size * sizeof(long long));
    start = clock();
    for (int y = 0; y < HEIGHT; y++) {
        for (int x = 0; x < WIDTH; x++) {
            long long L = (x > 0) ? integral[y * WIDTH + (x - 1)] : 0;
            long long U = (y > 0) ? integral[(y - 1) * WIDTH + x] : 0;
            long long D = (x > 0 && y > 0) ? integral[(y - 1) * WIDTH + (x - 1)] : 0;
            integral[y * WIDTH + x] = input[y * WIDTH + x] + L + U - D;
        }
    }

    unsigned char* normInt = (unsigned char*)malloc(size);
    long long max_val = integral[size - 1];
    for (long i = 0; i < size; i++) normInt[i] = (unsigned char)((integral[i] * 255) / max_val);
    fp = fopen("Snow_Integral_Normalized.raw", "wb");
    fwrite(normInt, 1, size, fp); fclose(fp); free(normInt);

    for (int y = half; y < HEIGHT - half; y++) {
        for (int x = half; x < WIDTH - half; x++) {
            int r1 = y - half - 1, c1 = x - half - 1;
            int r2 = y + half, c2 = x + half;
            long long A = (r1 >= 0 && c1 >= 0) ? integral[r1 * WIDTH + c1] : 0;
            long long B = (r1 >= 0) ? integral[r1 * WIDTH + c2] : 0;
            long long C = (c1 >= 0) ? integral[r2 * WIDTH + c1] : 0;
            long long D = integral[r2 * WIDTH + c2];
            output[y * WIDTH + x] = (unsigned char)((D - B - C + A) / (f_size * f_size));
        }
    }
    printf(">> Integral Filter Time: %.2f ms\n\n", (double)(clock() - start));

    fp = fopen("Snow_Filtered.raw", "wb");
    fwrite(output, 1, size, fp); fclose(fp);

    printf("Task 2-2 Success!\n");
    free(input); free(output); free(integral);
    return 0;
}