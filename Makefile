CC ?= gcc
CFLAGS ?= -Wall -Wextra -O2 -fopenmp -Iinclude

BMP_SOURCE := src/lib_bmp.c
BMP_HEADER := include/lib_bmp.h

.PHONY: all openmp neon clean

all: openmp

openmp: build/image_processing_openmp

neon: build/image_processing_neon

build/image_processing_openmp: src/image_processing_openmp.c $(BMP_SOURCE) $(BMP_HEADER) | build
	$(CC) $(CFLAGS) $< $(BMP_SOURCE) -o $@

build/image_processing_neon: src/image_processing_neon.c $(BMP_SOURCE) $(BMP_HEADER) | build
	$(CC) $(CFLAGS) $< $(BMP_SOURCE) -o $@

build:
	mkdir -p $@

clean:
	rm -rf build
