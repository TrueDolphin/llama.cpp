# llama.cpp on several old PCs

**This is an unofficial fork of [llama.cpp](https://github.com/ggml-org/llama.cpp).** llama.cpp is a free, open-source program written in C and C++ that runs AI language models on your own computer, with or without a graphics card. For the official version, its downloads and its documentation, go to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). Please don't report problems with this branch to them.

## What this branch adds

This branch makes llama.cpp faster on old x86 processors without AVX, and lets several of them write one answer together. One main machine runs llama.cpp. Each helper computes a share of every layer and sends its part back.

It was built for four AMD A4-3310MX machines (2 cores, SSE3) on a gigabit network. Together they write about 7.7 tokens a second with Qwen3.5-2B Q4_K_M. With guessing on, that becomes 8.4 for prose and up to 22 when editing code. One of them managed 0.47 with the official download.

It is an experiment, tested only with that model on those machines.

## Speed now

![Writing and reading speed by setup: official download 0.47 and 0.75 tokens a second, own build 0.63 and 0.86, SSE2 routines on one machine 2.69 and 5.91, four machines 7.69 and 33.12](examples/split-helper/speed-now.png)

![llama-server on four machines with guessing on: prose 8.39 tokens a second, new code 10.48, editing a README 14.42, editing code 21.76](examples/split-helper/speed-by-task.png)

"Guessing" means llama.cpp guesses the next few tokens and checks them all in one go. It helps most when text repeats, as in edits. Prose gains least: it ran at 7.66 without guessing.

![Writing speed after 34, 505 and 1,452 tokens of conversation: 6.89, 6.62 and 6.40 tokens a second with the attention layers shared, 6.57, 5.73 and 4.51 with attention on the main machine only](examples/split-helper/speed-by-length.png)

Long conversations hardly slow it down, because the machines also share the work of looking back over earlier text. These runs are from before the last two changes. The current code has not been measured on conversations this long.

## Install

### What you need

- Two or more x86-64 Linux machines on a **private** network. The helpers have no password and no encryption.
- With a single machine, skip the helper steps and leave out the `GGML_SPLIT` lines. The SSE2 routines still work.
- About 5 GB of free memory on the main machine, and about 1 GB on each helper.
- git, cmake and a C++ compiler. The tests used Ubuntu 26.04 and gcc 15.2.
- Optional: a Radeon graphics chip with OpenGL 4.3, access to `/dev/dri`, and the packages `libegl1 libegl-mesa0 libgl1-mesa-dri libgbm1`. It helps most with reading prompts and with guessing. Tested only on a Radeon HD 6480G.

### Build

Build once, then copy `split-helper` to the helpers. The main program and the helpers must come from the same commit.

```sh
git clone --depth 1 --branch sse2-cluster-split https://github.com/TrueDolphin/llama.cpp
cd llama.cpp

cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
  -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF \
  -DCMAKE_C_FLAGS=-march=amdfam10 -DCMAKE_CXX_FLAGS=-march=amdfam10
cmake --build build --target llama-server -j2

g++ -O3 -march=amdfam10 -fopenmp -std=c++17 -Iggml/include -Iggml/src -Iggml/src/ggml-cpu \
  examples/split-helper/split-helper.cpp \
  $(find build -name libggml-cpu.a) $(find build -name libggml.a) $(find build -name libggml-base.a) \
  -lm -lpthread -ldl -o split-helper
```

- `-march=amdfam10` fits AMD processors of that generation. Other processors need another value, and are untested.
- These options leave out the server's web page.
- If a helper says `libgomp.so.1` is missing, install `libgomp1` there.

### Run the helpers

On each helper:

```sh
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 GOMP_SPINCOUNT=20000 GGML_GPU_SCORE=1 GGML_GPU_LAYERS=0.75 \
  SPLIT_URGENT=1 SPLIT_EARLY=1 ./split-helper 7777
```

Leave out `GGML_GPU_SCORE=1` and `GGML_GPU_LAYERS=0.75` if there is no suitable graphics chip.

The helper asks Linux for a higher priority (`CAP_SYS_NICE`), and both sides ask for larger network buffers (`CAP_NET_ADMIN`). Without these permissions it still works, but slower. The tests ran in privileged containers.

### Run the main machine

Put in your helpers' addresses:

```sh
export GGML_SPLIT=192.0.2.1:7777,192.0.2.2:7777,192.0.2.3:7777
export GGML_SPLIT_TOP=128 GGML_SPLIT_LAG=1e6 GGML_SPLIT_OWN_BATCH=.25
export GGML_GPU_SCORE=1 GGML_GPU_SCORE_MAX=0.2 GGML_GPU_LAYERS=0.75   # only with a graphics chip
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1 GOMP_CPU_AFFINITY="0 1"

./build/bin/llama-server -m Qwen3.5-2B-Q4_K_M.gguf -t 2 -c 8192 -np 1 --cache-ram 512 --ctx-checkpoints 4
```

The helpers receive their share of the model from the main machine at start.

To guess ahead from repeated text, which suits editing, run `export LLAMA_SPEC_PAY=1` first (guess only while it saves time) and add this to the `llama-server` line:

```sh
--spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 15
```

The task graph above also used a small draft layer. The script that makes that file is not in this branch.

### Limits

- **Leave out `GGML_SPLIT_TOP`** if you use grammars, JSON mode, repetition penalties, logit bias or a top-k above 128. With it, each helper returns only its 128 best scores.
- One conversation at a time (`-np 1`) and no LoRA. Otherwise the delta-net and attention layers are shared matrix by matrix, which is slower. Whole attention layers also need flash attention and a 16-bit cache, which are llama.cpp's defaults.
- For scoring, the graphics chip handles only this model's output table (Q6_K, 2048 columns). For the layers it takes Q4_K, Q5_K and Q6_K matrices of up to 2048 columns.
- The current code has been tested on conversations of up to about 730 tokens, and earlier versions up to about 1,500.
- If a helper is lost, the main machine carries on alone, and slower.
- One helper crashed once during testing. A hardware fault is suspected, not proven.

### Settings

| Setting | Where | What it does |
|---|---|---|
| `GGML_SPLIT` | main | Helper addresses. Without it nothing is shared |
| `GGML_SPLIT_TOP` | main | Each helper returns only its best scores. Off by default |
| `GGML_SPLIT_OWN_BATCH` | main | Share of the work the main machine keeps. 0.25 suited three helpers, 0.40 two |
| `GGML_SPLIT_FFN=0`, `GGML_SPLIT_GDN=0`, `GGML_SPLIT_ATTN=0` | main | Share feed-forward blocks, delta-net layers or attention layers matrix by matrix instead of whole |
| `GGML_SPLIT_EXACT=1` | main | Helpers send their sums as 32-bit numbers instead of 16-bit ones. Slower |
| `GGML_SPLIT_BUFFER` | both | Network buffer in MB. 0 leaves it to Linux |
| `GGML_SPLIT_VERIFY=1` | main | Compares every number from the helpers with a local one. Slow |
| `GGML_SPLIT_LOG=1` | main | Prints timings |
| `GGML_GPU_SCORE=1` | both | Uses the graphics chip for the last step |
| `GGML_GPU_LAYERS` | both | Largest part of each layer matrix copied to the graphics chip, 0 to 1. 0.75 was used here. Off by default |
| `GGML_GPU_LAYERS_VERIFY=1` | both | Compares every layer number from the chip with the processor's. Slow |
| `SPLIT_URGENT=1` | helper | Sleeps while waiting, goes first while calculating |
| `SPLIT_EARLY=1` | helper | Sends a reply in pieces while computing the rest |

## What has been done

![Writing speed after each step, from 0.47 tokens a second with the official download to 7.58 with everything on four machines](examples/split-helper/speed-steps.png)

The base is llama.cpp `b13368`.

### Faster on one machine

- **SSE2 routines** (`arch/x86/sse2-k.h`). llama.cpp falls back to plain C for Q4_K, Q5_K and Q6_K on processors without AVX. These routines use what the chip does have: 0.63 to 1.45 tokens a second.
- **8-row layout** (`sse2-repack.h`). Weights are regrouped at load so eight rows are computed together. Reading went from 2.31 to 5.47.
- **One byte per weight.** Q5_K and Q6_K are unpacked at load, and the next weights are fetched ahead of time. With large memory pages, writing went from 1.86 to 2.69.
- **Inputs unpacked once.** The routines now unpack a layer's input once per call instead of once per group of rows, with the same results bit for bit. With smaller changes made at the same time, writing without guessing on four machines went from 7.10 to 7.58.
- **Graphics chip** (`sse2-gpu.h`). The last step scores all 248,320 possible tokens. An OpenGL shader does part of it while the processor does the rest: about 7 % faster on one machine. It also takes batches, four tokens per pass, which halves their scoring time.
- **Running state** (`sse2-gdn.h`). Qwen3.5 carries about 18 MB of state, which was copied, changed in four passes and copied back. It is now changed in place, one row at a time: 21.2 to 6.6 ms per token. The idea of skipping the copy comes from [TernaryNet #136](https://github.com/TernaryNet/llama.cpp/pull/136), [PrismML #407](https://github.com/PrismML-Eng/llama.cpp/pull/407) and [llama.cpp #29121](https://github.com/ggml-org/llama.cpp/pull/29121).

### Sharing the work

- **Every large matrix is divided by rows** (`sse2-net.h`). Each machine computes a block and the main machine puts the parts together.
- **Fewer trips over the network.** A round trip takes about 0.4 ms, so the number of trips matters more than the amount of data. Two matrices with the same input travel together. A feed-forward block is one trip (`sse2-ffn.h`), and so is a whole delta-net layer (`sse2-dnet.h`, `sse2-net-dnet.h`), which 18 of the model's 24 layers use. The other 6 are normal attention layers, also one trip each. About 49 trips per token remain.
- **Whole attention layers** (`sse2-attn.h`, `sse2-net-attn.h`). For every new token these layers look back over the whole conversation, which the main machine used to do alone. Now each machine does 2 of the 8 heads and keeps its own copy of the part of the history they need, as plain 32-bit numbers. The main machine still has the complete history, so nothing is lost with a helper. After 1,452 tokens, writing went from 4.51 to 6.40 tokens a second.
- **Batches are shared too**, which doubled reading speed and made guessing worthwhile.
- **Smaller and earlier replies.** Sums travel as 16-bit numbers with one scale per 64 rows, half the size of before. Helpers send a reply in up to four pieces while they compute the rest, and put batches of up to 32 tokens first. With graphics chips scoring batches as well, a code edit with guessing went from 10.76 to 15.43 tokens a second.
- **Helpers sleep while waiting and go first while calculating.** Before, 13 to 18 % of blocks took twice as long, because Linux put both threads on one core or let other programs in. Together with one trip per feed-forward block: 3.90 to about 5.1.
- **Larger network buffers from the start.** Linux starts small and grows slowly, which held back long prompts right after start: 9.8 to 14.7 tokens a second.

### Graphics chips in the layers

When 4 or more tokens are handled at once, as in reading a prompt or checking guesses, the graphics chip on each machine computes part of every layer matrix (`sse2-gpu-layer.h`). Its numbers are the processor's, bit for bit. In the test program, reading 505 tokens went from 24.3 to 36.2 tokens a second, and a code edit with the draft layer from 11.40 to 12.52.

- **The share adjusts itself.** The program times 16 settings while it runs and keeps the fastest, usually about half of the rows.
- **One large job instead of several small ones.** Handing over a job costs 0.25 to 0.4 ms, whatever its size. One job of 1,024 rows took 0.72 ms, four of 256 rows took 1.70 ms.
- **The driver needs processor time too.** It sends work to the chip from a thread of its own, which got no time because both cores were busy. The program sets `RADEON_THREAD=0`, which avoids that thread.

### Guessing ahead

- Guesses come from repeated text or from a small draft layer. The full model checks them all, so the text is the same with and without guessing.
- `LLAMA_SPEC_PAY=1` measures whether guessing saves time and mostly stops when it does not.
- The helpers also share the attention of the draft layer.
- llama.cpp adds up attention differently for one token than for several, which could change the text. This branch always does it one way. `GGML_FA_SPLIT_KV=1` brings the old way back.

### Where the time goes

Typical (median) times on the main machine for one token, with 1,452 tokens already in the conversation, measured before the last two changes. A whole token takes about 160 ms, including the scoring of all possible tokens and the occasional slow block.

| Part | Each | All |
|---|---|---|
| 24 feed-forward blocks | 2.4 ms | 57 ms |
| 18 delta-net layers | 2.1 ms | 37 ms |
| 6 normal attention layers | 2.5 ms | 15 ms |

Waiting for the helpers is 0.7 to 0.8 ms of each.

### How it was checked

- **Routines:** 216,000 answers per format against llama.cpp's plain C, with no mismatches in the exact half and the rest within 0.0002 %.
- **Delta-net layers and feed-forward blocks**, with 32-bit replies: 27.4 million numbers from the helpers were identical to the main machine's own. With guessing on, a few hundred to a few thousand of 33 to 41 million differed, by at most 0.0000038. The ones looked at all came from the graphics chips.
- **Attention layers**, with 32-bit replies: the same numbers as llama.cpp's own steps, on random weights and on one machine with the real model. With three helpers, 16.3 million numbers were identical to the main machine's own, and 5.6 million after loading a saved conversation.
- **16-bit replies:** 6.3 million numbers compared, with the main machine rounding its own the same way. 49 differed, all of them scores of possible tokens, by at most 0.0000019.
- **Scoring batches on the graphics chips:** 72 comparisons with the processor on three helpers, the same best token every time.
- **Layers on the graphics chips:** 223 million numbers recomputed on the processors of four machines, none differed.
- **All of it together**, reading 505 tokens and guessing: 189 million numbers from the helpers were identical to the main machine's own with chip scoring off. With it on, 5,286 differed, by at most 0.0000038. The ones looked at were all scores of possible tokens.
- **Losing a helper** at three points in an answer and once while reading: the main machine finished with the same text each time.
- **Memory checkers** on three helpers with the graphics chips on, reading 505 tokens and guessing: no errors.
- **Text quality:** sharing whole blocks adds numbers in another order, so the text can differ from one machine's. The effect on a 585-token test was about the same as switching off llama.cpp's flash attention. Sharing whole attention layers too made no clear difference on a 387-word test: -2.03 on average per word, against -2.03 on one machine and -2.02 before. Rounding to 16 bits can change words too, but showed no measurable loss: +0.006 ± 0.008 per word against 32 bits over 701 words, and +0.004 ± 0.008 against one machine over 526.

### Tried without gain

- UDP instead of TCP: 3.64 against 3.71 tokens a second.
- Shorter interrupt delays on the network cards, and keeping the processors out of deep sleep.
- Graphics chips in the layers for a single token: 0.83 ms together with the chip, 0.80 on the processor alone.
- Pinning the helpers' threads to cores. On the main machine it does help.
