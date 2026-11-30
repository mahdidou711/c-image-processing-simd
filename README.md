# C Image Processing SIMD

This project implements BMP image-processing kernels in C using scalar code,
OpenMP, and ARM NEON. It includes a Nagao filter benchmark and a sequence
processor for Sigma-Delta foreground detection, erosion, and dilation.

## Build

Use GNU Make and a C compiler with OpenMP support on a POSIX host. From the
repository root, either of these commands builds the default target:

```sh
make
make openmp
```

The sequence processor requires an ARM NEON compiler and a C library that
provides C11 `aligned_alloc`. Define the allocation alignment when building:

```sh
make neon CFLAGS='-Wall -Wextra -O2 -fopenmp -Iinclude -DALIGNMENT=32'
```

For cross-compilation, set `CC` to the target compiler. If you override
`CFLAGS`, include `-fopenmp -Iinclude` and the flags required by your ARM target.

Remove generated executables with:

```sh
make clean
```

## Executables

| Executable | Processing path | Local verification |
|---|---|---|
| `build/image_processing_openmp` | Scalar Nagao filter with OpenMP row parallelism. When the compiler defines `__ARM_NEON`, the build also includes a SIMD path. | Scalar/OpenMP build on x86-64 |
| `build/image_processing_neon` | ARM NEON and OpenMP for Sigma-Delta detection, erosion, and dilation. Includes `<arm_neon.h>` directly. | ARM build and execution untested |

### Nagao filter

Place a compatible BMP named `caterham_gris_bruit.bmp` in the working directory
and run the executable:

```sh
OMP_NUM_THREADS=4 ./build/image_processing_openmp
```

The default build benchmarks the filter with one thread and with the maximum
thread count configured by OpenMP. To write filtered BMPs instead, enable
`MODE_PHOTO` and disable `MODE_PERF` in `src/image_processing_openmp.c`, then
rebuild.

### ARM NEON sequence processor

On a compatible ARM host, place the 200 input frames at
`images_src/Image0.bmp` through `images_src/Image199.bmp` relative to the
working directory. Create the output directory before running:

```sh
mkdir -p images_simd
./build/image_processing_neon
```

The executable writes foreground masks and morphological outputs to
`images_simd/` and prints average processing times for each stage.

## Platform and input limits

- A native x86-64 compiler can build the scalar/OpenMP target. The `neon` target
  requires an ARM NEON toolchain and a compatible target.
- Input images are supplied separately. The BMP reader assumes a 54-byte header
  and packed 24-bit pixel data without row padding.
- The sequence kernels assume compatible frame dimensions and process fixed
  groups of pixels without a scalar tail. Use matching frames with widths
  of at least 64 pixels divisible by 32, and heights of at least three rows.

## Licensing

This project is distributed under the [MIT License](LICENSE).
