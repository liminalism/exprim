# jp2lam Benchmarks

Lossy encoding benchmarks comparing `jp2lam` with OpenJPEG 2.5.4 across public
and synthetic corpora. All runs time in-memory encoding from packed 8-bit
samples using five wavelet decomposition levels and 64 × 64 code-blocks. Each
`jp2lam` output is capped at the smaller of the nominal byte target and the
actual OpenJPEG 2.5.4 output length.

## Kodak 24 (AMD EPYC 7B12, Google Colab)

Measured at `0.5.0` (`00f112f`) on a high-memory Google Colab CPU runtime with
an AMD EPYC 7B12 (Rust 1.97.1, GCC 13.3.0, `-O3`, native CPU features,
in-memory JP2 output). Values are the mean of per-image median encoding times.
OpenJPEG decoded both streams for quality scoring.

| Target | jp2lam 1w | OpenJPEG 1w | jp2lam 4w | OpenJPEG 4w | Δ PSNR (dB) | Δ SSIMULACRA2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 bpp | 12.19 ms | 67.24 ms | 5.45 ms | 23.13 ms | +0.008 | +1.113 |
| 0.5 bpp | 14.79 ms | 67.41 ms | 6.53 ms | 23.54 ms | +0.008 | +0.818 |
| 1 bpp | 18.95 ms | 67.79 ms | 7.92 ms | 23.64 ms | +0.009 | +0.433 |
| 2 bpp | 27.35 ms | 68.03 ms | 10.61 ms | 24.30 ms | +0.011 | +0.170 |
| 4 bpp | 42.44 ms | 68.36 ms | 15.28 ms | 24.20 ms | +0.018 | +0.045 |

Quality deltas are mean `jp2lam` minus OpenJPEG scores. Every Kodak file met
its cap; the largest individual deficits were 0.022 dB PSNR and 0.236
SSIMULACRA2 points. The direct allocator retained all 398,545 generated passes
across 324 photographic preset encodes. Hard-capped encodes left at most three
uncommitted passes per block.

On the 7.4 MP holdout (`nightshot_iso_100`) at 1 bpp with four workers, peak
process RSS was 202 MiB, versus 165 MiB for OpenJPEG and 88 MiB for the
previous stored `jp2lam` encoder.

## Kodak 24 and holdouts (Intel Core i7-13700H, WSL2)

Measured with `jp6bench` (`fast-matched`, raw J2K, static OpenJPEG 2.5.4,
`-C target-cpu=native`, fat LTO) pinned to four distinct P-cores
(`taskset -c 0,2,4,6`, two interleaved rounds of 3 reps at 1 worker and 5 reps
at 4 workers).

### ICT LUT, branchless split-histogram seeding, and compact `u16` blocks (`e5b8015`)

Every encoded stream matched `00f112f` bit-for-bit across all 390 encodes
(zero cap failures, identical quality deltas).

| Target | `00f112f` 1w | `e5b8015` 1w | Δ 1w | OpenJPEG 1w | `00f112f` 4w | `e5b8015` 4w | Δ 4w | OpenJPEG 4w |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 bpp | 8.73 ms | 7.11 ms | −18.6% | 50.01 ms | 4.21 ms | 3.78 ms | −10.1% | 16.24 ms |
| 0.5 bpp | 10.88 ms | 9.21 ms | −15.3% | 50.29 ms | 5.03 ms | 4.64 ms | −7.7% | 16.37 ms |
| 1 bpp | 14.08 ms | 12.75 ms | −9.4% | 50.07 ms | 6.26 ms | 5.81 ms | −7.1% | 16.33 ms |
| 2 bpp | 20.97 ms | 19.28 ms | −8.0% | 50.16 ms | 8.67 ms | 8.23 ms | −5.1% | 16.62 ms |
| 4 bpp | 33.40 ms | 32.14 ms | −3.8% | 50.19 ms | 13.04 ms | 12.47 ms | −4.4% | 16.71 ms |

- 12 scikit-image holdouts at 4 bpp, 4 workers: mean 7.14 ms vs 7.90 ms for
  OpenJPEG (0.90×, −1.8% vs `00f112f`). All six small grayscale holdouts
  (`brick`, `camera`, `coins`, `moon`, `page`, `text`) trailed OpenJPEG
  (1.10×–1.52×) on this four P-core host.
- 6 large ICB images: 0.19×–0.68× OpenJPEG time at 1 worker and 0.24×–0.75× at
  4 workers.

Median peak process RSS across three runs on `nightshot_iso_100`
(3136 × 2352, 7.4 MP, `os.wait4` `ru_maxrss`):

| Rate | Workers | `00f112f` | `e5b8015` | Δ | OpenJPEG 2.5.4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 bpp | 1 | 264.7 MiB | 168.6 MiB | −96.1 MiB | 195.4 MiB |
| 1 bpp | 4 | 203.9 MiB | 171.4 MiB | −32.5 MiB | 189.5 MiB |
| 4 bpp | 1 | 218.2 MiB | 179.0 MiB | −39.2 MiB | 198.8 MiB |
| 4 bpp | 4 | 212.9 MiB | 184.9 MiB | −28.0 MiB | 188.6 MiB |

### Direct `u16` seeding and forward DWT updates (vs `e5b8015`)

All output hashes matched `e5b8015` bit-for-bit.

| Target / Image | Workers | `e5b8015` | Updated | Δ | OpenJPEG 2.5.4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Kodak 24, 0.25 bpp | 1 / 4 | 6.70 / 3.50 ms | 6.18 / 3.36 ms | −7.8% / −4.0% | 50.0 / 16.2 ms |
| Kodak 24, 1 bpp | 1 / 4 | 11.56 / 5.49 ms | 11.00 / 5.31 ms | −4.9% / −3.4% | 50.1 / 16.3 ms |
| Kodak 24, 4 bpp | 1 / 4 | 28.95 / 11.64 ms | 28.10 / 11.49 ms | −2.9% / −1.3% | 50.2 / 16.7 ms |
| `nightshot_7mp` single, 1 bpp | 1 | 255.6 ms (168.9 MiB) | 258.3 ms (148.5 MiB) | +1.1% (−20.4 MiB) | 647.9 ms (195.4 MiB) |
| `nightshot_7mp` single, 1 bpp | 4 | 103.6 ms (211.6 MiB) | 98.1 ms (215.3 MiB) | −5.3% | 231.3 ms (189.4 MiB) |
| `nightshot_7mp` 2048×2048, 1 bpp | 4 | 106.7 ms (156.9 MiB) | 96.9 ms (154.9 MiB) | −9.2% | 243.2 ms (222.9 MiB) |
| `synth24mp` single, 1 bpp | 1 | 1065.1 ms (521.1 MiB) | 976.1 ms (520.9 MiB) | −8.4% | 1999.8 ms (544.4 MiB) |
| `synth24mp` single, 1 bpp | 4 | 392.6 ms (618.8 MiB) | 379.3 ms (614.8 MiB) | −3.4% | 693.0 ms (548.2 MiB) |
| `synth24mp` 2048×2048, 1 bpp | 4 | 338.2 ms (397.0 MiB) | 323.1 ms (387.5 MiB) | −4.5% | 742.2 ms (464.2 MiB) |
| `synth48mp` single, 1 bpp | 1 | 2348.3 ms (937.2 MiB) | 2218.8 ms (973.0 MiB) | −5.5% | 4197.8 ms (1093.9 MiB) |
| `synth48mp` single, 1 bpp | 4 | 936.0 ms (1124.1 MiB) | 870.5 ms (1215.8 MiB) | −7.0% | 1457.8 ms (1071.1 MiB) |

Note on `ru_maxrss`: `synth24mp 2048×2048` at 1 worker varied between 325.6 and
443.4 MiB under default glibc settings, converging to 418.7 vs 418.3 MiB under
`MALLOC_MMAP_THRESHOLD_=4096`.

## Large tiled images (Intel Core i7-13700H, WSL2)

Raising `MULTI_TILE_WORKING_SET_CEILING` from 512 MiB to 2 GiB on 64-bit
targets keeps 48–64 MP tiled RGB frames on the single-pass multi-tile path
instead of falling back to the stored allocator. Callers needing strict bounded
memory pass `ResourceLimits::max_working_memory`.

| Case | Rate | Workers | Stored (512 MiB) | Multi (2 GiB) | Speedup | Stored RSS | Multi RSS | OpenJPEG ms | OpenJPEG RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `48mp_2048` | 1 bpp | 1 | 4657.4 ms | 1778.8 ms | 2.62× | 249.3 MiB | 1020.7 MiB | 3984.1 ms | 800.7 MiB |
| `48mp_2048` | 1 bpp | 4 | 1963.3 ms | 678.7 ms | 2.89× | 259.5 MiB | 647.8 MiB | 1452.9 ms | 808.2 MiB |
| `48mp_2048` | 4 bpp | 1 | 6946.2 ms | 4018.7 ms | 1.73× | 303.2 MiB | 1200.2 MiB | 3942.5 ms | 829.2 MiB |
| `48mp_2048` | 4 bpp | 4 | 2725.1 ms | 1351.4 ms | 2.02× | 334.9 MiB | 947.2 MiB | 1498.3 ms | 837.5 MiB |
| `48mp_1024` | 1 bpp | 1 | 4518.0 ms | 1748.0 ms | 2.58× | 228.1 MiB | 926.6 MiB | 3733.8 ms | 723.4 MiB |
| `48mp_1024` | 1 bpp | 4 | 1887.4 ms | 674.7 ms | 2.80× | 253.9 MiB | 717.9 MiB | 1370.4 ms | 726.5 MiB |
| `48mp_1024` | 4 bpp | 1 | 7027.9 ms | 4149.0 ms | 1.69× | 275.9 MiB | 1214.1 MiB | 3998.2 ms | 734.0 MiB |
| `48mp_1024` | 4 bpp | 4 | 2935.0 ms | 1350.1 ms | 2.17× | 310.4 MiB | 843.5 MiB | 1407.4 ms | 736.5 MiB |
| `64mp_2048` | 1 bpp | 1 | 6577.9 ms | 2393.9 ms | 2.75× | 295.3 MiB | 842.8 MiB | 5736.0 ms | 1040.1 MiB |
| `64mp_2048` | 1 bpp | 4 | 2726.2 ms | 969.3 ms | 2.81× | 366.2 MiB | 1060.5 MiB | 1965.9 ms | 1043.5 MiB |
| `64mp_2048` | 4 bpp | 4 | 3787.9 ms | 2017.3 ms | 1.88× | 360.9 MiB | 1133.7 MiB | 2035.1 ms | 1074.6 MiB |
