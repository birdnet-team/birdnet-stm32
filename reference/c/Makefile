# Host build of the reference C frontend.
CFLAGS ?= -O2 -std=c99 -Wall -Wextra

frontend_cli: frontend_cli.c birdnet_frontend.c birdnet_frontend.h
	$(CC) $(CFLAGS) -I. -o $@ frontend_cli.c birdnet_frontend.c -lm

clean:
	rm -f frontend_cli

.PHONY: clean
