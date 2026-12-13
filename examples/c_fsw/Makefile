CC ?= cc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -D_DEFAULT_SOURCE

hover_fsw: hover_fsw.c
	$(CC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f hover_fsw
