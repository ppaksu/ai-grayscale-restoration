CC ?= clang
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic

all: baselines

baselines: baselines.c
	$(CC) $(CFLAGS) $< -o $@ -lm

clean:
	rm -f baselines
