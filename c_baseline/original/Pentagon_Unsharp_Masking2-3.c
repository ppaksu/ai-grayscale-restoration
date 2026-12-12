#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>

#define WIDTH  512
#define HEIGHT 512

int main() {
    long size = (long)WIDTH * HEIGHT;
    unsigned char* input = (unsigned char*)malloc(size);
    unsigned char* output = (unsigned char*)malloc(size);

    FILE* fp = fopen("Pentagon.raw", "rb");
    if (!fp) {
        printf("Error: Cannot find 'Pentagon.raw'!\n");
        return -1;
    }
    fread(input, 1, size, fp);
    fclose(fp);

    float lambda = 0.3f;
    int f_size = 5; 
    int half = f_size / 2;

    printf("Processing Task 2-3: Unsharp Masking (lambda = 0.3)...\n");

    for (int y = 0; y < HEIGHT; y++) {
        for (int x = 0; x < WIDTH; x++) {
            float sum = 0;
            int count = 0;
            for (int fy = -half; fy <= half; fy++) {
                for (int fx = -half; fx <= half; fx++) {
                    int ny = y + fy;
                    int nx = x + fx;
                    if (ny >= 0 && ny < HEIGHT && nx >= 0 && nx < WIDTH) {
                        sum += input[ny * WIDTH + nx];
                        count++;
                    }
                }
            }
            float m = sum / count;

            float f = (float)input[y * WIDTH + x];
            float g = f + lambda * (f - m);

            if (g > 255) g = 255;
            if (g < 0) g = 0;

            output[y * WIDTH + x] = (unsigned char)g;
        }
    }

    fp = fopen("Pentagon_Sharpened.raw", "wb");
    fwrite(output, 1, size, fp);
    fclose(fp);

    printf("Task 2-3 Success: 'Pentagon_Sharpened.raw' saved.\n");

    free(input); free(output);
    return 0;
}