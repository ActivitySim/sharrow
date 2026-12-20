# Sharrow OMX benchmarks

`benchmark_mtc.py` is a standalone, cross-platform benchmark for the full-scale
MTC `skims.omx`. It needs only Python and [uv](https://docs.astral.sh/uv/).
The script installs its own Python dependencies and creates isolated cached
environments for the release and development versions of Sharrow. It does not
use `git`, `curl`, or a system archive utility.

Run the default comparison with either command:

```shell
uv run benchmarks/benchmark_mtc.py
python benchmarks/benchmark_mtc.py
```

The script downloads `data_full.tar.zst` from the MTC v1.3.4 release, validates
its published SHA256 checksum, and extracts it with `wring`. Downloads,
extracted data, exact GitHub source snapshots, and uv environments are cached in
the platform's user cache directory. Set `SHARROW_BENCHMARK_CACHE` or pass
`--cache-dir` to put the cache elsewhere.

By default, the benchmark compares the latest ActivitySim/Sharrow GitHub release
with:

```text
https://github.com/driftlesslabs/sharrow/tree/codex/openmatrix-0.4-performance
```

Select another development source using a branch name, an `OWNER/REPO@REF`
identifier, or a GitHub tree URL:

```shell
uv run benchmarks/benchmark_mtc.py --development feature/my-branch
uv run benchmarks/benchmark_mtc.py --development ActivitySim/sharrow@my-branch
uv run benchmarks/benchmark_mtc.py --development https://github.com/OWNER/REPO/tree/BRANCH
```

The default run executes one warmup and three measured repetitions of lazy,
eager (when available), and ActivitySim-style shared-memory reloads. Every trial
runs in a fresh process. Peak memory is sampled across the complete process
tree, so it includes the final dataset, temporary allocations, and child
workers. The timer includes construction of the shared-memory template,
allocation and reload for the shared strategy. A SHA-256 hash of the matrix
names, shapes, dtypes and all values is calculated after timing. The JSON
report records both commits, installed package versions and every trial.

### Comparing Windows performance

The Windows MTC OMX benchmark workflow runs three separate Windows VMs.
Each VM runs both stacks on the same file, rotating their order between
repetitions. The workflow measures shared-memory reloads only because the
older lazy loader can exceed the runner's memory. To reproduce one pair of
trial series locally, substitute the candidate commit for SHA.

```shell
uv run benchmarks/benchmark_mtc.py --release v2.16.2 --development driftlesslabs/sharrow@SHA --strategies shared --warmups 2 --repetitions 7
```

Sharrow 2.16.2 uses OpenMatrix 0.3.5.0 (PyTables). PR #92 uses OpenMatrix
0.4.0 (h5py). Each snapshot's OpenMatrix requirement determines its exact
pin in either role. Both use native file handles. This measures the combined
effect of upgrading Sharrow and OpenMatrix. Common direct dependencies and
Python are held fixed. The two stacks can have different transitive dependencies.

For a future comparison, set the workflow baseline or `--release` to
`driftlesslabs/sharrow@62206b391c50f390180ef4b291887d5a2dbb7b09` to use
the PR #92 implementation with OpenMatrix 0.4.0. A release tag for the
same implementation works too. New OpenMatrix requirements need an explicit
pin in the benchmark before they can be measured.

Useful options include:

```shell
# Quick comparison of the directly comparable lazy loaders
uv run benchmarks/benchmark_mtc.py --strategies lazy --warmups 0 --repetitions 1

# Use a previously available MTC skim file
uv run benchmarks/benchmark_mtc.py --omx /path/to/skims.omx

# Download data and build environments now, run trials later
uv run benchmarks/benchmark_mtc.py --prepare-only

# Force cache refreshes
uv run benchmarks/benchmark_mtc.py --refresh-data --rebuild-environments
```

The materialized dataset is about 6.8 GiB, while the release lazy loader can
peak near 17 GiB. A machine with at least 24 GiB of available memory and several
GiB of free cache space is recommended. Set `GITHUB_TOKEN` if unauthenticated
GitHub API rate limits are an issue.
