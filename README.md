# llama.cpp on several old PCs

**This is an unofficial fork of [llama.cpp](https://github.com/ggml-org/llama.cpp).** llama.cpp is a free, open-source program written in C and C++ that runs AI language models on your own computer, with or without a graphics card. For the official version, its downloads and its documentation, go to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). Please don't report problems with this branch to them.

## What this branch adds

This branch makes llama.cpp faster on old x86 processors without AVX, and lets several of them write one answer together. One main machine runs llama.cpp. The helpers compute a share of every layer, and all machines exchange their parts directly.

It was built for four AMD A4-3310MX machines (2 cores, SSE3) on a gigabit network. Together they write about 14.8 tokens a second with Qwen3.5-2B Q4_K_M. With guessing on, that becomes 18 for prose, 20 for new code and 45 when editing code. They read a prompt of a few hundred tokens at 51 to 55 tokens a second. One of them managed 0.47 with the official download.

One conversation can grow to 260,000 tokens, close to the model's limit, but it slows down a lot on the way. See [Long conversations](#long-conversations).

It is an experiment, tested only with that model on those machines.

## Speed now

![Writing and reading speed by setup: official download 0.47 and 0.75 tokens a second, own build without this code 0.65 and 0.89, this branch on one machine 3.53 and 7.85, on four machines 14.77 and 54.63](examples/split-helper/speed-now.png)

![llama-server on four machines with guessing on: prose 18.23 tokens a second, new code 19.71, editing a README 29.06, editing code 44.61](examples/split-helper/speed-by-task.png)

"Guessing" means llama.cpp guesses the next few tokens and checks them all in one go. It helps most when text repeats, as in edits. Prose gains least: it ran at 14.78 without guessing. The text is the same either way. With the draft layer loaded, which has to read the prompt too, the 387-token prompt was read at 51 instead of 55 tokens a second.

![Writing speed after 34, 505 and 1,452 tokens of conversation: 14.76, 13.68 and 13.02 tokens a second with the current code, 6.89, 6.62 and 6.40 when the attention layers were first shared, 6.57, 5.73 and 4.51 with attention on the main machine only](examples/split-helper/speed-by-length.png)

Long conversations slow it down only a little, because the machines also share the work of looking back over earlier text.

### Long conversations

![One conversation of 260,000 tokens on four machines. Reading falls from 47 to 6.6 tokens a second, writing from 14 to 2.0. Of six hidden codes the model finds six after 16,000 tokens, five after 65,000, four after 131,000 and two or three after that. With a full-size history, reading was already down to 13 and writing to 4.9 after 32,000 tokens](examples/split-helper/long-history.png)

For every new token, the 6 attention layers look back over the whole conversation. Far into a long one, that takes most of the time. With `GGML_SPLIT_PAST=8` every machine keeps that history in 8 bits instead of as 32-bit numbers, which takes a quarter of the memory and is faster to read:

| Tokens in the history | Reading, full size | Reading, 8 bits | Writing, full size | Writing, 8 bits |
|---|---|---|---|---|
| 1,024 | 48.5 | 54.5 | 13.0 | 14.1 |
| 8,192 | 30.7 | 43.6 | 9.6 | 11.8 |
| 32,768 | 13.4 | 25.7 | 4.9 | 7.5 |

Tokens a second, without guessing, in a small test program. The full-size numbers are from before this change.

**One text of 260,352 tokens.** The model's limit is 262,144. Reading took 6 hours and 18 minutes. Four-digit codes were hidden in the text every 2,000 tokens, and at six points the model was asked for six of them:

| Tokens read | Reading | Writing | Codes found |
|---|---|---|---|
| 16,384 | 39.0 | 10.3 | 6 of 6 |
| 32,768 | 29.6 | 8.0 | 5 of 6 |
| 65,536 | 19.4 | 5.6 | 5 of 6 |
| 131,072 | 11.3 | 3.5 | 4 of 6 |
| 196,608 | 8.4 | 2.5 | 2 of 6 |
| 260,352 | 6.6 | 2.0 | 3 of 6 |

- **It runs, but the model forgets.** Codes near the start and the end were found more often than those in the middle. Six questions per point only show the trend.
- **The 8 bits are not the cause.** Asked for all 46 codes in the first 32,768 and 65,536 tokens, the 8-bit history and the exact 32-bit one both found 40, with the same six wrong answers.
- **Memory:** about 3.1 KB per token on each helper instead of 12. At the end the program on the main machine used 5.2 GB.

**More than the model's limit** only works by searching. A separate script, not in this branch, put 6.2 million tokens into a word index and gave the model only the passages that matched each question. It got 19 of 21 questions right, at about 40 seconds each. Without the passages it got 1 of 12.

## Install

### What you need

- Two or more x86-64 Linux machines on a **private** network, where every machine can reach every other one. The helpers have no password and no encryption.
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
export SPLIT_BIND=192.0.2.1                                        # this helper's own address
export SPLIT_ALLOW=192.0.2.10,192.0.2.1,192.0.2.2,192.0.2.3        # the main machine and all helpers
export GGML_GPU_SCORE=1 GGML_GPU_LAYERS=0.9                        # only with a graphics chip
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1 GOMP_SPINCOUNT=2000000
export SPLIT_URGENT=1 SPLIT_EARLY=1 GGML_SPLIT_BUSY=50 GGML_SPLIT_SKIM=512

./split-helper 7777
```

`SPLIT_BIND` and `SPLIT_ALLOW` limit who can connect. Without them the helper answers anyone who reaches the port.

Both sides ask Linux for a higher priority (`CAP_SYS_NICE`), larger network buffers and direct access to the network card's queue (`CAP_NET_ADMIN`). Without these permissions it still works, but slower. The tests ran in privileged containers on the machines' own network (`hostNetwork`).

### Run the main machine

Put in your helpers' addresses:

```sh
export GGML_SPLIT=192.0.2.1:7777,192.0.2.2:7777,192.0.2.3:7777
export GGML_SPLIT_TOP=128 GGML_SPLIT_SKIM=512 GGML_SPLIT_LAG=1e6 GGML_SPLIT_OWN_BATCH=.25
export GGML_SPLIT_BUSY=50 GGML_SPLIT_URGENT=1
export GGML_GPU_SCORE=1 GGML_GPU_SCORE_MAX=0.2 GGML_GPU_LAYERS=0.9   # only with a graphics chip
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1 GOMP_CPU_AFFINITY="0 1"

./build/bin/llama-server -m Qwen3.5-2B-Q4_K_M.gguf -t 2 -c 8192 -np 1 --cache-ram 512 --ctx-checkpoints 4
```

The helpers receive their share of the model from the main machine at start.

For long conversations, run `export GGML_SPLIT_PAST=8` on every helper before starting it. On the main machine, run `export GGML_SPLIT_PAST=8 LLAMA_ATTN_ROT_DISABLE=1`, add `--cache-type-k q8_0 --cache-type-v q8_0` to the `llama-server` line, and raise `-c`. The second variable turns off a rotation of llama.cpp's own that the shared layers can't follow.

To guess ahead from repeated text, which suits editing, run `export LLAMA_SPEC_PAY=1` first (guess only while it saves time) and add this to the `llama-server` line:

```sh
--spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 15
```

The task graph above also used a small draft layer, with `--spec-type ngram-simple,draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.4`: up to three guesses, and none after a guess the draft layer gives less than 40 %. The script that makes that file is not in this branch.

### Limits

- **Leave out `GGML_SPLIT_TOP` and `GGML_SPLIT_SKIM`** if you use grammars, JSON mode, repetition penalties, logit bias or a top-k above 128, and for `llama-perplexity`. With them, each machine returns only its best scores.
- `GGML_SPLIT_SKIM` finds the best scores with a coarse first pass. It has not missed a likely token in any test (see below), but there is no proof that it never will.
- One conversation at a time (`-np 1`) and no LoRA. Otherwise the delta-net and attention layers are shared matrix by matrix, which is slower. Whole attention layers also need flash attention and a 16-bit cache, which are llama.cpp's defaults.
- For scoring, the graphics chip handles only this model's output table (Q6_K, 2048 columns). For the layers it takes Q4_K, Q5_K and Q6_K matrices of up to 2048 columns.
- Long conversations were read with a small test program. `llama-server` itself was tested with up to 6,326 tokens of history.
- At 260,000 tokens, memory and heat were close to the limit: 500 to 570 MB stayed free on the two helpers with 4 GB, one of which ran without `GGML_GPU_SCORE=1` to save memory. One processor reached 89 °C.
- If a helper is lost, the main machine carries on alone, and slower.
- Two of the four machines had processor faults on 31 December 2026: programs stopped at valid instructions, six times in one day. Both ran below their standard voltage. Back at standard voltage, neither had another one up to 2 January 2027, and the long read above ran in that time. This makes the low voltage the likely cause, not a proven one.

### Settings

| Setting | Where | What it does |
|---|---|---|
| `GGML_SPLIT` | main | Helper addresses. Without it nothing is shared |
| `GGML_SPLIT_TOP` | main | Each helper returns only its best scores. Off by default |
| `GGML_SPLIT_SKIM` | both | Rows scored exactly per machine and token, after a coarse pass over all of them. 512 was used here. Off by default |
| `GGML_SPLIT_LISTS=0` | main | Fills in a full table of scores for every token instead of a short list of the best |
| `GGML_SPLIT_MESH=0` | main | Machines answer the main one instead of exchanging directly |
| `GGML_SPLIT_BUSY` | both | Microseconds to ask the network card itself for data before waiting for its interrupt. 50 was used here. Off by default |
| `GGML_SPLIT_URGENT=1` | main | Goes before other programs while calculating |
| `GGML_SPLIT_PAST=8` | both | Keeps the history of the attention layers in 8 bits. For long conversations. Off by default |
| `LLAMA_ATTN_ROT_DISABLE=1` | main | llama.cpp's own setting. Needed with `--cache-type-k q8_0` |
| `GGML_SPLIT_OWN_BATCH` | main | Share of the work the main machine keeps. 0.25 suited three helpers, 0.40 two |
| `GGML_SPLIT_FFN=0`, `GGML_SPLIT_GDN=0`, `GGML_SPLIT_ATTN=0` | main | Share feed-forward blocks, delta-net layers or attention layers matrix by matrix instead of whole |
| `GGML_SPLIT_EXACT=1` | main | Helpers send their sums as 32-bit numbers instead of 16-bit ones. Slower |
| `GGML_SPLIT_BUFFER` | both | Network buffer in MB. 0 leaves it to Linux |
| `GGML_SPLIT_WINDOW` | main | KB a helper may have on its way during batches. 128 by default, 0 leaves it to Linux |
| `GGML_SPLIT_VERIFY=1` | main | Compares every number from the helpers with a local one. Slow |
| `GGML_SPLIT_LOG=1` | main | Prints timings |
| `GGML_GPU_SCORE=1` | both | Uses the graphics chip for the last step |
| `GGML_GPU_LAYERS` | both | Largest part of each layer matrix copied to the graphics chip, 0 to 1. 0.9 was used here. Off by default |
| `GGML_GPU_DIRECT=0` | both | Hands every job to the graphics chip through OpenGL |
| `GGML_GPU_LAYERS_VERIFY=1` | both | Compares every layer number from the chip with the processor's. Slow |
| `GGML_SPLIT_SKIM_VERIFY=1` | both | Scores all rows as well and reports what the coarse pass missed. Slow |
| `SPLIT_URGENT=1` | helper | Sleeps while waiting, goes first while calculating |
| `SPLIT_EARLY=1` | helper | Sends a reply in pieces while computing the rest |
| `SPLIT_BIND` | helper | Listens on this address only |
| `SPLIT_ALLOW` | helper | Addresses that may connect, separated by commas |
| `LLAMA_SPEC_WAIT=0` | main | The draft layer reads accepted tokens in a pass of their own instead of together with its first guess |

## What has been done

![Writing speed after each step, from 0.47 tokens a second with the official download to 14.76 with everything on four machines](examples/split-helper/speed-steps.png)

The base is llama.cpp `b13368`.

### Faster on one machine

- **SSE2 routines** (`arch/x86/sse2-k.h`). llama.cpp falls back to plain C for Q4_K, Q5_K and Q6_K on processors without AVX. These routines use what the chip does have: 0.63 to 1.45 tokens a second.
- **8-row layout** (`sse2-repack.h`). Weights are regrouped at load so eight rows are computed together. Reading went from 2.31 to 5.47.
- **One byte per weight.** Q5_K and Q6_K are unpacked at load, and the next weights are fetched ahead of time. With large memory pages, writing went from 1.86 to 2.69.
- **Inputs unpacked once.** The routines now unpack a layer's input once per call instead of once per group of rows, with the same results bit for bit. With smaller changes made at the same time, writing without guessing on four machines went from 7.10 to 7.58.
- **Graphics chip for the last step** (`sse2-gpu.h`). It scores all 248,320 possible tokens. An OpenGL shader does part of it while the processor does the rest: about 7 % faster on one machine. It also takes batches, four tokens per pass, which halves their scoring time.
- **Running state** (`sse2-gdn.h`). Qwen3.5 carries about 18 MB of state, which was copied, changed in four passes and copied back. It is now changed in place, one row at a time: 21.2 to 6.6 ms per token. The idea of skipping the copy comes from [TernaryNet #136](https://github.com/TernaryNet/llama.cpp/pull/136), [PrismML #407](https://github.com/PrismML-Eng/llama.cpp/pull/407) and [llama.cpp #29121](https://github.com/ggml-org/llama.cpp/pull/29121).

### Sharing the work

- **Machines exchange directly** (`sse2-mesh.h`, `sse2-net-mesh.h`). For up to 32 tokens at a time, no block goes through the main machine any more. Each machine keeps some rows of the running sum: it adds up everyone's 16-bit sums for those rows, normalises them and sends the result to all others as their next input. Everyone computes the same numbers whoever takes part, so the text stays the same if a helper is lost. Longer batches still go through the main machine. 9.05 to 10.36 tokens a second.
- **No sleeping between blocks.** Each wait is now so short that waking up takes longer. The threads keep looking, and ask the network card itself instead of waiting for its interrupt (`GGML_SPLIT_BUSY`): 10.36 to 11.08.
- **Every large matrix is divided by rows** (`sse2-net.h`). Each machine computes a block and the main machine puts the parts together.
- **Fewer trips over the network.** A round trip takes about 0.4 ms, so the number of trips matters more than the amount of data. Two matrices with the same input travel together. A feed-forward block is one trip (`sse2-ffn.h`), and so is a whole delta-net layer (`sse2-dnet.h`, `sse2-net-dnet.h`), which 18 of the model's 24 layers use. The other 6 are normal attention layers, also one trip each. That left about 49 trips per token, until the machines began to exchange directly.
- **Whole attention layers** (`sse2-attn.h`, `sse2-net-attn.h`). For every new token these layers look back over the whole conversation, which the main machine used to do alone. Now each machine does 2 of the 8 heads and keeps its own copy of the part of the history they need, as plain 32-bit numbers. The main machine still has the complete history, so nothing is lost with a helper. After 1,452 tokens, writing went from 4.51 to 6.40 tokens a second.
- **History in 8 bits** (`sse2-attn.h`). Keys and values are first turned with a Hadamard rotation, which spreads a few large numbers over all of them, so 8 bits are enough. The products of two turned vectors stay the same. Scores and sums are then computed in whole numbers, 16 earlier tokens at a time, which fits the processor's fastest memory. With 32,768 tokens of history, writing went from 4.9 to 7.5 tokens a second and reading from 13.4 to 25.7. In both kinds of history, earlier tokens with a weight below e⁻²⁵ of the largest are skipped.
- **Batches are shared too**, which doubled reading speed and made guessing worthwhile.
- **Smaller and earlier replies.** Sums travel as 16-bit numbers with one scale per 64 rows, half the size of before. Helpers send a reply in up to four pieces while they compute the rest, and put batches of up to 32 tokens first. With graphics chips scoring batches as well, a code edit with guessing went from 10.76 to 15.43 tokens a second.
- **Helpers sleep while waiting and go first while calculating.** Before, 13 to 18 % of blocks took twice as long, because Linux put both threads on one core or let other programs in. Together with one trip per feed-forward block: 3.90 to about 5.1.
- **Larger network buffers from the start.** Linux starts small and grows slowly, which held back long prompts right after start: 9.8 to 14.7 tokens a second.
- **Long answers arrive while the main machine is still computing.** Linux holds back its acknowledgements while nobody reads a connection, unless the window it offers stays the same. The helpers' answers for long prompts then crawled in, about 45 packets every 20 ms. A fixed window of 128 KB, set again before every batch because Linux forgets it, solves that: reading 505 tokens went from about 44 to about 51 tokens a second when repeated.

### Scoring

The last step gives each of the 248,320 possible tokens a score, from a table far larger than any other matrix here.

- **A coarse pass first** (`sse2-skim.h`). A copy of the table with 2 bits per weight ranks all rows. The 256 columns that differ most between rows keep 4 bits. Each machine then scores its best 512 rows exactly, so every score that comes back is the full one, bit for bit. 13.36 to 14.76 tokens a second.
- **Short lists instead of full tables.** llama.cpp copied and searched a table of 248,320 scores for every token. With `GGML_SPLIT_TOP` only the few hundred real scores are passed on, and the sampler reads them with a new call, `llama_get_logits_list_ith`. The full table is still filled in whenever something asks for it. New code with guessing went from 22.3 to 23.2 tokens a second in the test program.

### Graphics chips in the layers

The graphics chip on each machine computes part of the layer matrices (`sse2-gpu-layer.h`). Its numbers are the processor's, bit for bit. At first this only paid with 4 or more tokens at once, as in reading a prompt or checking guesses. In the test program, reading 505 tokens went from 24.3 to 36.2 tokens a second, and a code edit with the draft layer from 11.40 to 12.52.

- **Jobs go straight to the kernel** (`sse2-gpu-direct.h`). OpenGL needs 0.2 to 0.35 ms to hand over a job. The program records the driver's commands for each kind of job once and sends them again with other inputs and places, which takes 0.02 ms. The kernel checks every job as before, and anything unknown in a recording goes through OpenGL. With whole-number arithmetic in place of floats, the chip now helps with single tokens too: 11.08 to 13.36 tokens a second.
- **The share adjusts itself.** The program times 16 settings while it runs and keeps the fastest, usually about half of the rows. Long batches come too rarely to try settings, so there it sets the share directly, so that chip and processor finish together. That took reading from 38 to about 44 tokens a second.
- **Weights are stored 64 rows side by side**, so neighbouring threads of the chip read neighbouring memory, and bytes become numbers by a plain conversion instead of a packing function. Together: from about 15 to about 25 billion weights a second. Scoring one token also uses the new order, and went from about 17 to 12 ms.
- **One large job instead of several small ones.** Handing over a job costs 0.25 to 0.4 ms, whatever its size. One job of 1,024 rows took 0.72 ms, four of 256 rows took 1.70 ms.
- **The driver needs processor time too.** It sends work to the chip from a thread of its own, which got no time because both cores were busy. The program sets `RADEON_THREAD=0`, which avoids that thread.
- **Places on the chip are given back.** Every recorded job has a place in a table on the chip. Helpers kept the places of earlier server starts, so the table filled up and the chip was no longer used, with the larger model below after 16 starts. Now a dropped matrix returns its place.
- **A fixed clock helps a little.** The driver's automatic mode often leaves the chip at 275 MHz, probably because each job is too short to notice. Writing `high` to `/sys/class/drm/card*/device/power_dpm_force_performance_level` on all four machines keeps it at 444 MHz: prose with guessing went from 18.77 to 19.42 tokens a second and new code from 19.41 to 20.54 (one run each). The graphs above were measured in automatic mode. The chips get warmer, so watch the temperature and write `auto` afterwards.

### Guessing ahead

- Guesses come from repeated text or from a small draft layer. The full model checks them all, so the text is the same with and without guessing.
- **No guess after a doubtful one.** The draft layer stops when it gives its best guess less than 40 % (`--spec-draft-p-min 0.4`). A finer rule that also counts the guesses before it gained only 1 %.
- **One pass less per round.** The draft layer has to read the accepted tokens before it can guess again. It now does so together with its first guess.
- `LLAMA_SPEC_PAY=1` measures whether guessing saves time and mostly stops when it does not. It covers both kinds of guesses.
- The helpers also share the attention of the draft layer.
- Picking the next token no longer sorts or copies all 248,320 scores when a few of the best are enough. The choices are the same.
- llama.cpp adds up attention differently for one token than for several, which could change the text. This branch always does it one way. `GGML_FA_SPLIT_KV=1` brings the old way back.

### Where the time goes

Average times on the main machine for one token without guessing:

| Part | Each | All | Each, after 1,452 tokens | All, after 1,452 tokens |
|---|---|---|---|---|
| 24 feed-forward blocks | 1.26 ms | 30 ms | 1.23 ms | 30 ms |
| 18 delta-net layers | 1.17 ms | 21 ms | 1.20 ms | 22 ms |
| 6 normal attention layers | 1.01 ms | 6 ms | 1.92 ms | 12 ms |
| Scoring and everything else | | 10 ms | | 11 ms |

About two thirds of each block is calculating. The rest is exchanging sums: 0.3 to 0.4 ms per block, two short exchanges each.

### How it was checked

**llama.cpp's own checks for a pull request**

Text quality with `llama-perplexity`: WikiText-2 test set, 8 chunks of 512 tokens, compared with the unchanged llama.cpp `b13368` on a processor with AVX2.

| Program | Perplexity | KL divergence from the AVX2 build | Same most likely token |
|---|---|---|---|
| Unchanged, AVX2 | 13.63 ± 0.87 | | |
| This branch, one machine | 13.67 ± 0.88 | 0.0038 ± 0.0001 | 95.8 % |
| This branch, four machines | 13.64 ± 0.87 | 0.0039 ± 0.0001 | 95.9 % |

Such a difference is normal between two builds. Unchanged llama.cpp built without AVX, as for these machines, has a KL divergence of 0.0040 ± 0.0002 from the AVX2 build on the first 3 chunks. On the same chunks this branch has 0.0038 on one machine and 0.0040 on four.

The four machines ran without `GGML_SPLIT_TOP` and `GGML_SPLIT_SKIM`, because this test needs every score. The first chunk was run eight times on four machines. Seven gave the same numbers in every digit, with the graphics chips on or off. One came out at 8.2946 instead of 8.2925, on the day two of the machines had processor faults (see [Limits](#limits)).

Speed with `llama-bench`, on A4-3310MX machines, tokens a second:

| Program | Reading 64 | Writing 16 | Reading 512 | Writing 128 |
|---|---|---|---|---|
| Unchanged, one machine | 0.89 | 0.65 | not run | not run |
| This branch, one machine | 7.74 | 3.49 | 7.85 | 3.53 |
| This branch, four machines | 46.16 | 15.32 | 59.15 | 15.01 |

- **`test-backend-ops`** checks the results of every operation on the processor against ggml's plain C reference: 23,351 tests of 112 operations passed, none failed. Five cases were left out because they need more than 5 GB of memory. About a quarter of the tests ran on an A4-3310MX, the rest on an i5-4460T with the same options (`-march=x86-64 -msse3 -mpopcnt`).
- **`ctest`**: 65 tests passed (21 of the main group, 44 others), both built for these machines and built for processors with AVX2. A debug build passed 20 of the main group. One of them, `test-llama-context`, went over its 25-minute limit on this processor and was finished in parts: no failure in any of its 156 models. Not run: four tests that need a model download, the seven others in the "model" and "python" groups, and the parts of llama.cpp's CI that use other models.
- The compiler (gcc 15.2) gives no warnings in either build.

**Checks of this branch's own parts**

- **Routines:** 216,000 answers per format against llama.cpp's plain C, with no mismatches in the exact half and the rest within 0.0002 %.
- **Guessing:** llama-server gave the same text with and without it in four tests of 160 to 220 tokens.
- **Losing a helper** at seven points in an answer or while reading: the main machine finished with the same text each time. It also happened once for real, when a helper machine failed.
- **Coarse pass:** compared with scoring everything on prose, code and an edit, 550 tokens in all. The best token was never missed, nor any of the best 40. Further down it does leave some out: 4 to 5 % of each machine's best 128 rows.
- **Layers on the graphics chips:** 289 million numbers recomputed on the processors of four machines, none differed. The current code: another 347 million, none differed.
- **Numbers from the helpers**, with 32-bit replies: 190 million compared with the main machine's own while reading 505 tokens and guessing, none differed.
- **Memory checkers** on three helpers with the graphics chips on, reading 505 tokens and guessing: no errors.
- **16-bit sums:** rounding can change words, but showed no measurable loss: +0.006 ± 0.008 per word against 32 bits over 701 words.
- **8-bit history:** perplexity over eight separate texts, 6,144 tokens in all: 15.529 with exact 32-bit numbers, 15.549 with 16 bits, 15.528 with 8 bits.
- **8-bit history in `llama-server`:** a prompt of 6,326 tokens was read at 50.1 tokens a second instead of 40.0, and the answer after it written at 13.5 instead of 11.5 (one run each, no guessing). The wording of answers can change: two of three short ones did.
- **Full-size history after this change:** three test answers of 160 to 220 tokens with guessing, and two of them also without, were the same as before it, character for character.
- **Places on the chip:** one server start takes more than 130 of them on each helper. Five starts in a row fitted into 600.

### Tried without gain

- UDP instead of TCP: 3.64 against 3.71 tokens a second.
- Shorter interrupt delays on the network cards, and keeping the processors out of deep sleep.
- Graphics chips in the layers for a single token through OpenGL: 0.83 ms together with the chip, 0.80 on the processor alone. Handing over jobs directly changed that, see above.
- A quick first pass with one bit per weight to find the likely tokens: too slow on the graphics chip to pay off. The one with 2 bits is what is used now.
- Fewer columns in the coarse pass: with 1,664 of 2,048 it already missed likely tokens in 0.8 % of the cases.
- Storing the attention history in another order: 7.07 against 7.10 tokens a second.
- Guessing more the longer the repeated text is: faster without the draft layer (15.1 to 16.6 on a README edit), slightly slower with it.
- Pinning the helpers' threads to cores. On the main machine it does help.
- Letting Qwen3.5-2B think first: 11 of 20 coding and maths questions right, 12 without, with about 2,100 tokens an answer.
- Running some of Qwen's layers twice, as others have tried with larger models: 41 to 48 of 76 questions right, against 51 for the unchanged model.

### Being tried: a larger model

NVIDIA's Nemotron-Labs-Dory2.0-4B also runs on these four machines, **but the code for it is not in this branch yet**. It passes its text through the middle layers once or more often ("loops"). First results, tokens a second in `llama-server`, clock fixed:

| | Qwen3.5-2B | Dory, one loop | Dory, two loops |
|---|---|---|---|
| Prose | 19.4 | 11.2 | 8.1 |
| New code | 20.5 | 12.2 | 8.7 |
| 76 mixed questions, no thinking | 51 right | 63 right | 63 right |
| 77 harder coding tasks, no thinking | not run | 11 right | 24 right |
| The same tasks, with up to 2,000 tokens of thinking | not run | 25 right | 36 right |

All speeds are with guessing. For Dory, a small layer trained on its own answers with one loop makes the guesses. The quality tests ran on a PC. In the coding tasks, the answer itself was cut off after 900 tokens. Without thinking, that stopped 50 of the 77 answers with one loop and 45 with two, about half of them in the middle of the code, so those two scores would be higher with more room. With thinking it stopped 6 and 2. Without the limit, the model often thinks for more than 4,000 tokens and never gets to an answer.
