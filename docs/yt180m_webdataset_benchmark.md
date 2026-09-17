# YT-Temporal-180M WebDataset benchmark

This benchmark measures the complete preprocessing path on a small subset:

1. sample MP4 files across the first-character video directories;
2. decode audio with parallel, single-threaded FFmpeg processes;
3. downmix and resample to mono 16 kHz PCM16;
4. divide each recording into complete 10-second chunks;
5. remove chunks classified as silent;
6. optionally shuffle retained WAVs in a large bounded buffer;
7. write wav-only, uncompressed WebDataset tar shards directly to `$SCRATCH`;
8. verify the completed tar members.

The source metadata is not read. Output keys have the form
`<YT-id>_00001of00034`. The final incomplete chunk of each video is discarded.
By default, a 10-second chunk is retained when at least 25% of its non-overlapping
100 ms windows have an RMS level above -50 dBFS. This corresponds to at least
2.5 seconds of active audio in total, which does not need to be contiguous.

## Jean Zay interactive pre/post benchmark

From a Jean Zay front end, request an interactive shell on the `prepost`
partition. This reserves one 12-core CPU for at most 30 minutes:

```bash
srun \
    --account=YOUR_ACCOUNT \
    --partition=prepost \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=12 \
    --hint=nomultithread \
    --time=00:30:00 \
    --pty bash
```

Once the shell has been allocated, run the benchmark from the repository root:

```bash
cd /path/to/audio-embeddings
module load ffmpeg/6.1.1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

.venv/bin/python -u scripts/benchmark_yt180m_webdataset.py \
    --dataset-root /path/to/datasets/YT-Temporal-180M \
    --output-dir "$SCRATCH/YT-Temporal-180M-webdataset/benchmarks/$SLURM_JOB_ID" \
    --max-videos 256 \
    --workers "$SLURM_CPUS_PER_TASK"
```

The run uses 12 FFmpeg worker processes, one FFmpeg thread per worker, and
approximately 1 GiB per shard. To repeat it with a larger subset during another
interactive allocation, change `--max-videos`.

Exit the interactive shell with `exit` when the benchmark is complete.

## Large pre-shard shuffle benchmark

The proposed production shuffle holds 100,000 retained WAVs before shard
writing. At 10 seconds, mono 16 kHz PCM16, this is approximately 29.81 GiB of
audio payload and about 3,200 average source videos. Once full, every new WAV
randomly displaces one buffered WAV into the tar writer. The remaining buffer is
randomized and drained after conversion. This is a streaming, bounded-memory
shuffle rather than a full in-memory permutation of the projected 90 million
WAVs.

Benchmark it on the 48-core `compil_h100` node with FFmpeg 8.1, 96 workers, and
the exact 4,096-video manifest from the unshuffled run:

```bash
module load ffmpeg/8.1
UNSHUFFLED_MANIFEST=/path/to/unshuffled-run/selected-videos.txt

.venv/bin/python -u scripts/benchmark_yt180m_webdataset.py \
    --dataset-root /path/to/datasets/YT-Temporal-180M \
    --input-manifest "$UNSHUFFLED_MANIFEST" \
    --output-dir "$SCRATCH/YT-Temporal-180M-webdataset/benchmarks/shuffle_100k_96_workers_$SLURM_JOB_ID" \
    --max-videos 4096 \
    --workers 96 \
    --shuffle-buffer-samples 100000
```

Compare conversion wall time, aggregate throughput, CPU utilization, output
size, failures, and retained chunks with the unshuffled FFmpeg 8.1 result. The
peak shuffle-buffer row confirms the real payload held during the run.

Every run writes:

- `benchmark.json`: measured throughput and a linear 90-million-WAV
  projection;
- `selected-videos.txt`: the exact paths used, reusable with
  `--input-manifest`;
- `failures.jsonl`: paths and FFmpeg errors for failed inputs;
- `shard-*.tar`: benchmark WebDataset shards.

The retained overall progress bar reports completed videos, ETA, aggregate
audio real-time factor, average CPU utilization, created WAV count, created
audio hours, average input/output throughput, and cumulative input/output
volume. When enabled, it also reports current and peak shuffle-buffer occupancy,
and displays a temporary drain progress bar at the end. Read volume is the size
of completed source MP4s; written volume is the WebDataset tar data produced so
far, including the open shard. Created audio hours are computed as written WAV
count times 10 seconds divided by 3,600. Short discovery, drain, and verification
progress bars disappear after completion.

YT-Temporal-180M refers to 180 million frames sampled every 5 seconds, not
180 million source videos. Each 10-second WAV corresponds to two such frames,
so the default projection targets 90 million WAVs, representing exactly
250,000 hours of created audio. Runtime is extrapolated from the benchmark's
measured retained-WAV throughput.

The projected full conversion time is only a first-order estimate. Repeat the
same recorded manifest with different CPU/worker settings, and run a larger
sample before choosing production concurrency.
