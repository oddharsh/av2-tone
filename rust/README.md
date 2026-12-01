# rust

`av2-tone`, a safe-Rust AV2 still-image decoder, and `av2-check`, the harness
that holds it to pristine AVM 1.0.0. The [top-level README](../README.md) has
the crate's rules and status; this file covers what's built and how it's
checked.

```bash
rust/ci.sh                    # fmt, cargo test, clippy -D warnings
rust/oracle/build.sh          # pristine AVM, decoder only, plus av2oracle, av2trace and av2xform
bun rust/corpus.ts            # 66 stills into rust/build/corpus (needs encoder/build.sh --tuned)
cargo run --release --manifest-path rust/Cargo.toml -p av2-check -- rust/build/corpus
cargo run --release --manifest-path rust/Cargo.toml -p av2-check -- --headers rust/build/corpus
cargo run --release --manifest-path rust/Cargo.toml -p av2-check -- --entropy 300
cargo run --release --manifest-path rust/Cargo.toml -p av2-check -- --trace --coverage rust/build/corpus
cargo run --release --manifest-path rust/Cargo.toml -p av2-check -- --dequant rust/build/corpus
cargo run --release --manifest-path rust/Cargo.toml -p av2-check -- --recon rust/build/corpus
cargo run --release --manifest-path rust/Cargo.toml -p av2-check -- --intra rust/build/corpus
bun rust/gen/cdf.ts           # regenerate the CDF tables (after oracle/build.sh)
bun rust/gen/defs.ts          # regenerate AVM's constants and lookup tables
```

## Scope

One intra key frame in a single-picture sequence: what this repo's encoder
writes for a still at speed 6, with `tool-unlock=6` and aadhar.sh's qmseg
flags. Anything outside it is refused as `Unsupported` with the feature named:
multi-frame headers, film grain, loop restoration,
quantization-matrix OBUs, more than one tile group, `TX_MODE_SELECT`,
signalled 3-way and uneven 4-way partitions, delta q, lossless segments and
intra DIP. Speed 6 writes none of these.

## What's built, in pipeline order

- **Headers:** the AVIF container, OBU framing, the sequence header and the key
  frame's header, tile grid included.
- **The entropy decoder:** AVM's multi-symbol arithmetic decoder (`entdec.c`),
  its bool, literal, bypass and unary reads, `tell` and `tell_frac`, and AV2's
  CDF adaptation. In AV2, unlike AV1, each CDF carries its own counter and
  three per-interval rates.
- **The default CDFs:** `gen/cdf.ts` reads `FRAME_CONTEXT`'s layout out of
  AVM's headers and has a C probe run AVM's own `av2_setup_past_independence`
  for every base_qindex bucket and `reduced_tx_part_set`. The generated tables
  are checked in, and the generator refuses an AVM tree that's dirty or not at
  v1.0.0. `gen/defs.ts` takes the enums, `#define`s and lookup tables the
  parse needs (scan orders included) out of AVM the same way.
- **Tiles:** each tile's bytes (tile-size fields included) and the frame
  context it starts from.
- **The tile parse:** every symbol in a still. That covers partitions (with
  the semi-decoupled luma and chroma trees AV2 uses at 64x64) and mode info
  (intra modes, CFL and MHCCP, MRL, FSC, palette, intra block copy and its
  vector, segment ids, CDEF, CCSO and GDF flags). It also covers transform
  types (with the IST secondary transform and CCTX) and every coefficient: end
  of block, base and low-range levels, signs, Golomb-Rice high ranges, TCQ
  states, parity hiding, and the forward-skip path for identity transforms.
  AVM interleaves coefficients with modes block by block, so the parse can't
  stop short of them.
- **Dequantization:** each segment's DC and AC steps, the quantization matrix
  for the block's size, type and plane, TCQ's second pass (which walks the
  scan back from the end of block and dequantizes one bit finer), and the
  cross-chroma rotation CCTX applies to a U/V pair. One AVM detail worth
  knowing: a segment's own matrix level reaches only transforms up to 8x8;
  larger ones take segment 0's level, so qmseg's level 12 never touches a
  16x16.
- **The inverse transforms:** IST, AV2's secondary transform, as a reduced
  4x4 or 8x8 matrix over the first coefficients in scan order; then the
  primary row and column passes, each with its own shift and clamp, after a
  1/sqrt(2) prescale for 2:1 blocks. 64-point sides run at 32 and repeat each
  sample. AVM writes the DCTs as partial butterflies and the rest as matrix
  products; `itx.rs` uses matrix products for all of them, which equals the
  butterfly because the sums are exact (they wrap at 32 bits as AVM's `int`
  does) and the DCT tables have the symmetry the butterfly assumes. A unit
  test holds the tables to that. The data-driven transforms (DDTX, FDDT) are
  left out: AVM uses them only for inter blocks, and a key frame has none.
- **Reconstruction, inline with the parse:** as AVM's `parse_decode_block`
  does it, each transform block is predicted and its residual added before
  the next is read, so a prediction sees exactly the neighbours AVM's does.
  The order carries AVM's quirks: chroma under CFL waits for the block's
  last 64x64 luma unit, and an intra-block-copy block is predicted whole
  before any of its residual. A 4x4 map of what's decoded in the current
  superblock (`is_mi_coded`) decides which above-right and below-left
  samples exist.
- **Intra prediction:** palette, DC (with IBP's blend), V, H, the three
  smooth modes, Paeth, and every directional angle: the edge filters, the
  4-tap interpolation luma uses and the 2-tap chroma uses, wide angles, IBP's
  second prediction, and the multiple-reference-line builder with its
  two-line average.
- **Chroma from luma:** the chroma block's DC prediction plus alpha times
  its co-located luma's difference from the neighbouring luma's average.
  The luma is downsampled by whichever of AVM's three filters the sequence
  names, and padded past the frame's edge. Alpha is signalled, or derived
  from up to 8 neighbouring luma and chroma pairs through AVM's
  table-driven divider. MHCCP, the third form, fits a 3-tap filter (a luma
  sample, its square and a constant) to a window of neighbours by
  Gaussian elimination in AVM's 16-bit fixed point, and every product that
  can overflow 32 bits wraps as AVM's does. One edge detail cost a run:
  the neighbour clamps compare against the frame buffer's width rounded up
  to a multiple of 8, not the frame's.
- **Intra block copy:** the block vector, as AVM derives it (`mvref.rs`):
  the candidate list `av2_find_mv_refs` builds for an intrabc block (its
  intrabc neighbours by AVM's spatial scan, the DRL reorder, the reference
  vector bank every block updates, a clamp, and four default vectors), the
  chosen candidate plus the coded difference, and the bank update after
  each block. Of AVM's list builder only that much applies to an intra
  frame: no temporal, warp, derived or global candidates. Every vector in
  the corpus lands on a whole sample, so the prediction is a copy. Morph
  then rescales the luma by an alpha and beta fitted, the way block
  adaptive weighted prediction fits them, between the block's top and left
  neighbours and its reference's.

- **Deblocking** (`deblock.rs`): AVM's edge decisions (the filter length
  from the smaller transform on the two sides, shorter for chroma and at
  superblock rows and tile columns; thresholds from each side's quantizer
  and the frame's deltas) and its kernel, which picks how many samples to
  move from the second derivatives across the edge and moves them along a
  ramp. It runs in AVM's order (each superblock's vertical edges, then the
  previous one's horizontal edges) and keeps AVM's caching of an edge's
  parameters along a block, which the corpus shows changes nothing.
- **CDEF** (`cdef.rs`): each 64x64 filter block's strengths, from the index
  the parse read into its first block; each 8x8's direction and variance
  from its luma; the luma primary strength scaled by that variance; and
  the kernel, which moves each sample toward its neighbours along the
  direction and across it, every difference squeezed by `constrain`. AVM
  filters in place through line and column buffers, but those buffers only
  ever hand it unfiltered samples, with a sentinel outside the frame, so
  the port filters from a copy of the deblocked frame with that border.

- **CCSO** (`ccso.rs`): each sample's offset, looked up from the deblocked
  luma under it (before CDEF): the luma's band, and for each of two
  neighbours along the signaled direction whether it sits above, near or
  below by more than the quantizer step. The offset lands on the CDEF
  output wherever the CCSO unit's flag is on, clamped to the bit depth.
  AVM's padded luma copy repeats the edge samples, which clamping the
  position matches, since no tap reaches past the padding.

- **GDF** (`gdf.rs`), on luma: each 2x2 cell's four Laplacian sums and
  class over the 4x4 window around it; each sample's 22 features (18
  pairs of opposite neighbours' differences, each clipped by a per-class
  alpha, and the cell's Laplacians); three weighted sums of them, quantized
  to 16 levels each, that index a table of int8 errors; and that error,
  scaled, added to the luma. It runs in loop restoration's stripes (64 rows,
  offset 8 up) and past a stripe's edges reads the lines AVM saves for
  them: deblocked rows inside the frame, the stripe's own outer row at the
  frame's top and bottom. The tables come from AVM through `gen/defs.ts`.

With that, av2-tone decodes the whole still: `decode_obus` returns the
frame after every filter, cut to its conformance window, and on all 66
corpus stills every output sample equals AVM's.

## How it's checked

**`av2oracle`** decodes with AVM as built. It borrows the decoder through
AVM's public thread-worker hook, so AVM needs no patch, and reads the parsed
headers, tile buffers and starting `FRAME_CONTEXT` out of AVM's own structs.
It also writes the planes as raw 16-bit samples. `av2-check` diffs all of it
and prints the first pixel difference as (plane, x, y): on all 66 stills
there is none. `--headers` lets pixel differences through; every other check
still fails the run.

**`av2trace`** is the same pristine source built with `CONFIG_ACCOUNTING`, a
stock build option that logs every symbol AVM reads with its value, coding
mode, cost in 1/65536 bits and block. `av2-check --trace` names the first
symbol where the two parses part ways by the AVM function and line that read
it, and `--coverage` lists every read site the corpus reached. Four stills keep
`av2trace --digest`'s symbol count and hash in `av2-tone/tests/fixtures`, so
`cargo test` checks the whole parse without AVM installed. They keep
`av2oracle`'s whole output too, its hash of the planes included, so
`cargo test` also checks every output sample.

**`av2-check --entropy`** has AVM's own encoder (`entenc.c`) write random
streams over every alphabet size from 2 to 16, with adaptation on and off. The
Rust decoder must recover every symbol, match AVM's `tell` after every
operation, and end with AVM's CDFs.

**`av2xform`** links pristine AVM with the linker's `--wrap` in front of
`av2_inverse_transform_block`, the one call `decodeframe.c` makes per
transform block. For each it prints the block's plane, position, size, type
and eob, the dequantized coefficients AVM hands the inverse transform (after
CCTX, before IST), and the destination samples before and after: the
prediction, then the reconstruction. `av2-check --dequant` matches blocks by
plane and position and refuses any difference in size, type, eob or a single
coefficient. A run with the quantization matrices turned off fails 804 of
1,333 blocks on a 3-file sample, and one with TCQ's extra shift dropped
fails 136, so the check sees both. ELF linkers have `--wrap` and Apple's ld
doesn't, so on macOS `build.sh` skips `av2xform`.
(`CONFIG_INSPECTION`'s coefficient dump can't stand in: `ifd_inspect_superblock`
copies `MAX_SB_SQUARE` bytes of 4-byte coefficients, a quarter of them.)

**`av2-check --recon`** takes the same dumps one step further: once a
block's coefficients match, AVM's prediction plus av2-tone's residual,
clipped to the bit depth, must be AVM's reconstruction, sample for sample.
The prediction is AVM's, so the transforms are checked before prediction
exists. The corpus reaches every 1-D kernel at every size AVM defines it,
every 64-point shape but 4x64 and 64x4, and all four IST size classes, both
scan orientations and an intra block copy block among them, though only
188 blocks use IST. Planting a defect shows what the check sees: skipping
IST fails 188 blocks, flipping its transpose 182, dropping the 1/sqrt(2)
prescale 11,197, tiling 64-point sides instead of repeating samples 452,
and dropping the rounding offset 29,028. Widening either clamp fails none:
no block in the corpus reaches them, so they're ported but unverified.

**`av2-check --intra`** checks prediction the same way. `av2xform` also
wraps `av2_predict_intra_block_facade`, `av2_build_inter_predictors` and
`av2_build_morph_pred`, so its dump is every step of AVM's reconstruction
in decode order. av2-tone decodes with a hook that sees each step as it
lands. The step has to be AVM's next one (same kind, plane, position and
size) and its samples have to be AVM's; then the hook writes AVM's samples
over it, so every prediction is checked against exactly the neighbours AVM
used, and a mistake can't spill into the blocks after it. A predictor
av2-tone hasn't built is counted and replaced by AVM's samples instead of
failing the run. On all 66 stills, every one of the 104,335 steps lands in
AVM's order, and all 45,651 intra predictions match, chroma from luma
included. Planted defects (measured on the corpus's first 57 stills):

| defect | predictions that fail |
|---|---|
| no edge filter | 2,867 |
| no IBP on directional modes | 1,123 |
| no IBP on DC | 6,492 |
| 2-tap interpolation for luma too | 2,183 |
| no above-right samples | 3,056 |
| no below-left samples | 2,302 |
| `is_mi_coded` ignored | 2,107 |
| rectangular DC by division | 1,418 |
| no two-line MRL average | 1,234 |
| MRL's above row at a superblock top | 57 |
| Paeth's tie toward the top | 0 |

Paeth's tie-break never decides a sample in the corpus (no tie between
distinct left and top values ever comes up), so it's ported but unverified.

For chroma from luma:

| defect | predictions that fail |
|---|---|
| signalled alpha's U and V signs swapped | 2,416 |
| MHCCP without its regularization | 1,230 |
| MHCCP's products in plain 32-bit (no pre-shift) | 1,286 |
| MHCCP's direction ignored | 697 |
| derived alpha sampling from the first neighbour, not the middle | 413 |
| neighbour clamps at the frame's width, not the buffer's | 190 |
| the wrong one of the three luma downsampling filters | 7 to 225, by file and filter |

One path no corpus block reaches, so it's ported but unverified: the
luma average's every-other-sample rule for sides over 32. MHCCP's
reference offsets at a 4:2:0 superblock's top were in the same place until
`full-8b420-shipped-qp40` joined the corpus (see below). A third looks
like a path and isn't: the chroma window's padding row is never read by
the fit.

For intra block copy (on the first 59), a wrong vector usually points off the
decoded area and stops the decode, which counts as caught:

| defect | what fails |
|---|---|
| no reference vector bank | 58 files stop |
| no bank updates | 58 files stop |
| the bank's hit budget ignored | 1,147 copies, 17 files stop |
| no DRL reorder | 598 copies |
| every candidate weighted as adjacent | 490 copies, 2 files stop |
| the first two default vectors swapped | 6 files stop |
| morph's alpha left at 1 | 1,651 morphs |
| morph's samples taken from the first, not the middle | 669 morphs |
| morph's beta rounded down, not toward zero | 68 morphs |

Unreached, so unverified: the candidate clamp, the rounding of a
reference vector to the block's precision (every candidate is already
whole), the 16-comparison budget for duplicates, and morph's padding and
its right-edge clamp, both only at the frame's edge.

`--intra --no-feed` leaves AVM's samples out entirely: av2-tone
reconstructs the frame from its own, and on all 66 stills every one of the
104,335 steps still matches. That's the whole frame before the loop filters,
bit for bit.

`av2xform` also wraps `av2_loop_filter_frame` and dumps every plane after
it, so `--intra` holds the deblocked frame to AVM's too: all 118 deblocked
planes (on the 40 stills that deblock, the monochrome still's one plane
among them) match, fed or not.
Planted defects: no shorter filter at superblock rows fails 70 planes, no
delta-q offsets 63, always the widest filter 68, no shorter chroma filter
at tile columns 2, and ignoring the dual tree's chroma records stops 21
files. Three rules never decide a sample in the corpus, so they're ported
but unverified: the skip rule (it matters only inside a skipped block over
64 samples), the length clip at the frame's edge, and averaging two sides'
thresholds (every edge here has the same quantizer on both).

It wraps `av2_cdef_frame` the same way: all 172 planes after CDEF (on
the 58 stills that run it) match, fed or not. Planted defects:

| defect | planes that differ |
|---|---|
| `constrain` not floored at 0 | 152 |
| rounding without its step toward zero | 150 |
| secondary strength 2 bumped by 1, as 3 is | 140 |
| skipped 8x8s left out though the frame filters them | 128 |
| chroma given a direction with no primary strength | 100 |
| a tie in the direction search going to the later direction | 98 |
| chroma damping not lowered by 1 | 97 |
| the variance scaling rounding with 7, not 8 | 46 |
| the primary taps picked before the bit-depth shift | 27 |
| the clamp's lower bound dropped | 8 |
| 0, not the sentinel, outside the frame | 3 |

Unreached, so unverified: leaving skipped 8x8s out, and the strength
index of -1 that comes with it (a single-picture stream fixes
CDEF-on-skip at adaptive, and AVM's encoder always sets it); the
variance cap; secondary strength 3 (it means 4); and the 4:4:0 direction
map (no encoder here writes 4:4:0). The 4:2:2 map is verified now (below).

And `ccso_frame`: all 99 planes after CCSO (3 on each of the 33 stills
that run it) match, fed or not. Planted defects:

| defect | planes that differ |
|---|---|
| 0, not the repeated edge sample, past the frame | 31 |
| the two neighbours' classes swapped in the lookup | 30 |
| CCSO reading the luma after CDEF, not before | 27 |
| the bands one bit coarser | 20 |
| the table read band-outermost | 17 |
| "above" taken at the step, not past it | 16 |
| "not below" missing the step itself | 10 |
| every unit filtered, its flag ignored | 8 |
| support 3's two neighbours swapped | 4 |
| chroma reading luma at its own position, not scaled | 2 |

Unverified: the clamp to the bit depth (no offset pushes a sample past
either end). The unit lookup for subsampled chroma and filter support 5
were unverified on the first 59 and are verified now (below).

And `gdf_filter_frame`: all 142 planes after GDF (on the 48
stills that run it, though GDF writes only luma) match, fed or not, and so
does every output sample of all 66 stills. Planted defects, with the
planes `--intra --no-feed` fails and the stills whose pixels no longer
match:

| defect | planes | stills |
|---|---|---|
| every block filtered, its flag ignored | 43 | 43 |
| the backward neighbour of each pair left out | 43 | 43 |
| the bias left out | 43 | 43 |
| the Laplacian window not offset up and left by 1 | 43 | 43 |
| the stripes not offset 8 rows up | 42 | 42 |
| the two lines below a stripe in the wrong order | 42 | 42 |
| the guided row, not deblocked lines, above every stripe | 41 | 41 |
| the six rows above taking the lines in the wrong order | 40 | 40 |
| the error's rounding offset dropped | 31 | 31 |
| a tie between the vertical and horizontal sums going to vertical | 19 | 13 |
| the Laplacian features without the 8-bit shift | 16 | 16 |
| a tile row's first stripe reading saved lines, not across the edge | 3 | 3 |
| no reuse of the last block row's flags | decode error | 3 |

Unverified: 12-bit input, which GDF shifts down to 10 bits, and the QP
buckets' boundary at qindex 172 (195 and 220 at 10 bits). The one at 147
is verified now (below).

**The corpus** is the fixture frame at 8 and 10 bits, 4:2:0 and 4:4:4, and qp
40, 105 and 180. Each runs at speed 6 four ways: plain, with `tool-unlock=6`, with qmseg,
and with both. Four full frames add 2x2 tiles at 64, 128 and 256px
superblocks. Three crops add 64px superblocks (alone and tiled) and
`reduced-tx-part-set`. Two more switch trellis quantization off, which drops
TCQ from the sequence header: for a still, AVM forces TCQ on whenever the
sequence allows it, and parity hiding only runs without it. The last two
force chroma from luma's luma downsampling filter to 0 and 1: AVM's
adaptive choice picks 2 for every other 4:2:0 still here. Seven more
each reach a path the others leave unchecked: 4:2:2 at 10 bits plain and
8 bits shipped, monochrome, qp 0 at 10 bits, qp 147 at 8 bits (qindex 147,
one of GDF's bucket boundaries), and two full 8-bit 4:2:0 frames at the
shipped config, qp 40 and 180. A rerun of `corpus.ts` reproduces every
file byte for byte. The planted-defect counts above were measured on the
first 59; the paths those seven verify are listed below.

**What the seven verify.** Each row is a path no earlier still decided,
the defect planted in it, and what `--intra --no-feed` then fails on the
66:

| path | defect | fails |
|---|---|---|
| MHCCP's luma offsets at a 4:2:0 superblock's top | offsets dropped | 36 steps, `full-8b420-shipped-qp40` |
| CDEF's 4:2:2 direction map | no conversion | 10 planes, both 4:2:2 stills |
| CCSO's unit lookup for subsampled chroma | indexed as luma | 2 planes, `full-8b420-shipped-qp180` |
| CCSO's filter support 5 | its two neighbours swapped | 1 plane, `crop-10b444-base-qp0` |
| GDF's QP bucket boundary at qindex 147 | the cutoff moved by one | 1 plane, `crop-8b420-base-qp147` |

They came out of 46 candidate stills (4:2:2, monochrome, AQ modes, qp 0
to 180 and the two GDF boundaries, a 300x220 crop, full frames at each
config) run against a planted defect for every path still unverified.
The seven are one still per path hit, a second 4:2:2 still (8 bits at the
shipped config, beside 10 bits plain), and monochrome, which reaches none
of those paths but is a format the corpus never held.

**What stays unverified, and why.** Each of these defects fails nothing
on the 66 or on the 39 candidates left out:

- Out of this encoder's reach. 12-bit: AVM 1.0.0's encoder refuses it
  ("12-bit is not supported in AV2 encoder"). 4:4:0: avifenc can't write
  it. Deblocking's threshold averaging needs different quantizers on an
  edge's two sides, and a still here never has them: its segments carry
  only QM levels, AQ modes write no segmentation on a still, and delta q
  is refused. CDEF's skipped 8x8s and strength index -1: a single-picture
  stream fixes CDEF-on-skip at adaptive, and the encoder always turns it on.
- Encoder or content choices no still made: the inverse transform's two
  clamps, Paeth's tie-break, chroma from luma's luma average over 32, the
  intra block copy candidate clamp, precision rounding and duplicate
  budget, morph's padding and right-edge clamp, deblocking's skip rule and
  frame-edge length clip, CDEF's variance cap and secondary strength 3,
  CCSO's clamp to the bit depth, and GDF's bucket boundary at 172. Some
  may need content the fixture frame doesn't have (full-range edges, ties
  between distinct neighbours); qp 0, 20, 40, 105, 147, 172 and 180 across
  the configs tried didn't reach them.
