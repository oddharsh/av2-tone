// av2xform.c: every transform block pristine AVM reconstructs, for the Rust
// decoder's reconstruction to be diffed against one block at a time.
//
// The linker's --wrap puts this file's __wrap_av2_inverse_transform_block in
// front of AVM's own (idct.c), which decodeframe.c calls once per transform
// block with coefficients, after dequantization and AV2's cross-chroma
// transform (CCTX) and before the secondary transform (IST). AVM itself is
// linked as built, untouched. For each call it prints
//
//   txb <plane> <x> <y> <tx_size> <tx_type> <eob> <use_ddt> <reduced_tx_set>
//   dq <count> <index>:<value> ...      the nonzero dequantized coefficients,
//                                       index into the tx_size_2d buffer AVM
//                                       hands the inverse transform
//   pred <w*h samples>                  the destination before the call: the
//                                       block's prediction
//   recon <w*h samples>                 the destination after it
//
// It also wraps the two predictors decodeframe.c calls, and prints what each
// left in the frame:
//
//   intra <plane> <x> <y> <tx_size> <mode> <angle_delta> <palette> <mrl> <cfl>
//         <dip> then the w*h predicted samples on the next line
//                                       av2_predict_intra_block_facade, once
//                                       per intra transform block; mode is
//                                       the PREDICTION_MODE (chroma mapped),
//                                       cfl is cfl_idx for a CFL chroma block
//                                       and -1 otherwise
//   inter <plane> <x> <y> <w> <h>       av2_build_inter_predictors, which on
//         then the w*h samples          a key frame means intra block copy
//   refdv <mi_row> <mi_col> <count> <row>,<col> ...
//                                       av2_find_mv_refs for an intra-block-
//                                       copy block: the candidate vectors (in
//                                       1/8 pel) the coded one is relative to
//   inter's line also ends in the block's vector (row, col, 1/8 pel) and
//   precision: ... <w> <h> <row> <col> <precision>
//   deblock <plane> 0 0 <w> <h>         av2_loop_filter_frame: each plane of
//         then the w*h samples          the frame buffer (8-aligned) after
//                                       deblocking
//   cdef <plane> 0 0 <w> <h>            av2_cdef_frame: the same, after CDEF
//         then the w*h samples
//   ccso <plane> 0 0 <w> <h>            ccso_frame: the same, after CCSO
//         then the w*h samples
//   gdf <plane> 0 0 <w> <h>             gdf_filter_frame: the same, after GDF
//         then the w*h samples
//   morph 0 <x> <y> <w> <h>             av2_build_morph_pred, which rescales
//         then the w*h samples          an intra-block-copy block's luma
//                                       after it is copied
//
// x and y are the block's position in its plane, in samples. A block whose
// eob is 0 is still reported; AVM's own function returns without touching
// the destination for it.
//
//   av2xform <file.obu>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "avm/avm_decoder.h"
#include "avm/avmdx.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/av2_loopfilter.h"
#include "av2/common/cdef.h"
#include "av2/common/ccso.h"
#include "av2/common/gdf.h"
#include "av2/common/idct.h"
#include "av2/common/reconinter.h"
#include "av2/common/mvref_common.h"
#include "av2/common/reconintra.h"

void __real_av2_inverse_transform_block(const MACROBLOCKD *xd, const tran_low_t *dqcoeff, int plane,
                                        TX_TYPE tx_type, TX_SIZE tx_size, uint16_t *dst, int stride, int eob,
                                        int use_ddt, int reduced_tx_set);

static void samples(const char *key, const uint16_t *dst, int stride, int w, int h) {
  printf("%s", key);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) printf(" %u", dst[y * stride + x]);
  printf("\n");
}

void __real_av2_predict_intra_block_facade(const AV2_COMMON *cm, MACROBLOCKD *xd, int plane, int blk_col,
                                          int blk_row, TX_SIZE tx_size);
void __real_av2_build_inter_predictors(const AV2_COMMON *cm, MACROBLOCKD *xd, int plane, MB_MODE_INFO *mi,
                                       const BUFFER_SET *dst_orig, int build_for_refine_mv_only,
                                       int build_for_decode, int bw, int bh, int mi_x, int mi_y,
                                       uint16_t **mc_buf, CalcSubpelParamsFunc calc_subpel_params_func);

// Where dst sits in plane's frame buffer, as (x, y); exits if it isn't in it.
static void locate(const MACROBLOCKD *xd, int plane, const uint16_t *dst, int stride, int *x, int *y) {
  const YV12_BUFFER_CONFIG *buf = xd->cur_buf;
  const ptrdiff_t off = dst - buf->buffers[plane];
  if (stride != buf->strides[plane > 0] || off < 0) {
    fprintf(stderr, "a block outside the frame buffer\n");
    exit(1);
  }
  *x = (int)(off % stride);
  *y = (int)(off / stride);
}

void __wrap_av2_predict_intra_block_facade(const AV2_COMMON *cm, MACROBLOCKD *xd, int plane, int blk_col,
                                          int blk_row, TX_SIZE tx_size) {
  __real_av2_predict_intra_block_facade(cm, xd, plane, blk_col, blk_row, tx_size);
  const MB_MODE_INFO *m = xd->mi[0];
  const struct macroblockd_plane *pd = &xd->plane[plane];
  const int stride = pd->dst.stride;
  const uint16_t *dst = &pd->dst.buf[(blk_row * stride + blk_col) << MI_SIZE_LOG2];
  int x, y;
  locate(xd, plane, dst, stride, &x, &y);
  const int mode = plane == 0 ? m->mode : get_uv_mode(m->uv_mode);
  printf("intra %d %d %d %d %d %d %d %d %d %d\n", plane, x, y, (int)tx_size, mode, m->angle_delta[plane > 0],
         m->palette_mode_info.palette_size[plane > 0], plane == 0 ? m->mrl_index : 0,
         plane > 0 && m->uv_mode == UV_CFL_PRED ? m->cfl_idx : -1, plane == 0 ? m->use_intra_dip : 0);
  samples("pred", dst, stride, tx_size_wide[tx_size], tx_size_high[tx_size]);
}

void __wrap_av2_build_inter_predictors(const AV2_COMMON *cm, MACROBLOCKD *xd, int plane, MB_MODE_INFO *mi,
                                       const BUFFER_SET *dst_orig, int build_for_refine_mv_only,
                                       int build_for_decode, int bw, int bh, int mi_x, int mi_y,
                                       uint16_t **mc_buf, CalcSubpelParamsFunc calc_subpel_params_func) {
  __real_av2_build_inter_predictors(cm, xd, plane, mi, dst_orig, build_for_refine_mv_only, build_for_decode, bw,
                                    bh, mi_x, mi_y, mc_buf, calc_subpel_params_func);
  const struct macroblockd_plane *pd = &xd->plane[plane];
  int x, y;
  locate(xd, plane, pd->dst.buf, pd->dst.stride, &x, &y);
  printf("inter %d %d %d %d %d %d %d %d\n", plane, x, y, bw, bh, mi->mv[0].as_mv.row, mi->mv[0].as_mv.col,
         (int)mi->pb_mv_precision);
  samples("pred", pd->dst.buf, pd->dst.stride, bw, bh);
}

void __real_av2_find_mv_refs(const AV2_COMMON *cm, const MACROBLOCKD *xd, MB_MODE_INFO *mi,
                              MV_REFERENCE_FRAME ref_frame, uint8_t ref_mv_count[MODE_CTX_REF_FRAMES],
                              CANDIDATE_MV ref_mv_stack[][MAX_REF_MV_STACK_SIZE],
                              uint16_t ref_mv_weight[][MAX_REF_MV_STACK_SIZE],
                              int_mv mv_ref_list[][MAX_MV_REF_CANDIDATES], int_mv *global_mvs,
                              WARP_CANDIDATE warp_param_stack[][MAX_WARP_REF_CANDIDATES],
                              int max_num_of_warp_candidates,
                              uint8_t valid_num_warp_candidates[INTER_REFS_PER_FRAME]);

void __wrap_av2_find_mv_refs(const AV2_COMMON *cm, const MACROBLOCKD *xd, MB_MODE_INFO *mi,
                              MV_REFERENCE_FRAME ref_frame, uint8_t ref_mv_count[MODE_CTX_REF_FRAMES],
                              CANDIDATE_MV ref_mv_stack[][MAX_REF_MV_STACK_SIZE],
                              uint16_t ref_mv_weight[][MAX_REF_MV_STACK_SIZE],
                              int_mv mv_ref_list[][MAX_MV_REF_CANDIDATES], int_mv *global_mvs,
                              WARP_CANDIDATE warp_param_stack[][MAX_WARP_REF_CANDIDATES],
                              int max_num_of_warp_candidates,
                              uint8_t valid_num_warp_candidates[INTER_REFS_PER_FRAME]) {
  __real_av2_find_mv_refs(cm, xd, mi, ref_frame, ref_mv_count, ref_mv_stack, ref_mv_weight, mv_ref_list,
                          global_mvs, warp_param_stack, max_num_of_warp_candidates, valid_num_warp_candidates);
  if (ref_frame != INTRA_FRAME) return;
  const int n = ref_mv_count[INTRA_FRAME];
  printf("refdv %d %d %d", xd->mi_row, xd->mi_col, n);
  for (int i = 0; i < n && i < MAX_REF_MV_STACK_SIZE; i++)
    printf(" %d,%d", ref_mv_stack[INTRA_FRAME][i].this_mv.as_mv.row, ref_mv_stack[INTRA_FRAME][i].this_mv.as_mv.col);
  printf("\n");
}

void __real_av2_loop_filter_frame(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm, MACROBLOCKD *xd, int plane_start,
                                  int plane_end, int partial_frame);

// Every plane of the frame buffer, as a filter stage left it.
static void frame_planes(const char *stage, const YV12_BUFFER_CONFIG *f, int num_planes) {
  for (int p = 0; p < num_planes; p++) {
    const int w = p ? f->uv_width : f->y_width, h = p ? f->uv_height : f->y_height;
    printf("%s %d 0 0 %d %d\n", stage, p, w, h);
    samples("pred", f->buffers[p], f->strides[p > 0], w, h);
  }
}

void __wrap_av2_loop_filter_frame(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm, MACROBLOCKD *xd, int plane_start,
                                  int plane_end, int partial_frame) {
  __real_av2_loop_filter_frame(frame, cm, xd, plane_start, plane_end, partial_frame);
  frame_planes("deblock", frame, av2_num_planes(cm));
}

void __real_av2_cdef_frame(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm, MACROBLOCKD *xd,
                           cdef_init_fb_row_t cdef_init_fb_row_fn);

void __wrap_av2_cdef_frame(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm, MACROBLOCKD *xd,
                           cdef_init_fb_row_t cdef_init_fb_row_fn) {
  __real_av2_cdef_frame(frame, cm, xd, cdef_init_fb_row_fn);
  frame_planes("cdef", frame, av2_num_planes(cm));
}

void __real_ccso_frame(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm, MACROBLOCKD *xd, uint16_t *ext_rec_y);

void __wrap_ccso_frame(YV12_BUFFER_CONFIG *frame, AV2_COMMON *cm, MACROBLOCKD *xd, uint16_t *ext_rec_y) {
  __real_ccso_frame(frame, cm, xd, ext_rec_y);
  frame_planes("ccso", frame, av2_num_planes(cm));
}

void __real_gdf_filter_frame(AV2_COMMON *cm);

void __wrap_gdf_filter_frame(AV2_COMMON *cm) {
  __real_gdf_filter_frame(cm);
  frame_planes("gdf", &cm->cur_frame->buf, av2_num_planes(cm));
}

bool __real_av2_build_morph_pred(const AV2_COMMON *const cm, MACROBLOCKD *const xd, const BLOCK_SIZE bsize,
                                 const int mi_row, const int mi_col);

bool __wrap_av2_build_morph_pred(const AV2_COMMON *const cm, MACROBLOCKD *const xd, const BLOCK_SIZE bsize,
                                 const int mi_row, const int mi_col) {
  const bool ok = __real_av2_build_morph_pred(cm, xd, bsize, mi_row, mi_col);
  const struct macroblockd_plane *pd = &xd->plane[0];
  int x, y;
  locate(xd, 0, pd->dst.buf, pd->dst.stride, &x, &y);
  printf("morph 0 %d %d %d %d\n", x, y, block_size_wide[bsize], block_size_high[bsize]);
  samples("pred", pd->dst.buf, pd->dst.stride, block_size_wide[bsize], block_size_high[bsize]);
  return ok;
}

void __wrap_av2_inverse_transform_block(const MACROBLOCKD *xd, const tran_low_t *dqcoeff, int plane,
                                        TX_TYPE tx_type, TX_SIZE tx_size, uint16_t *dst, int stride, int eob,
                                        int use_ddt, int reduced_tx_set) {
  const YV12_BUFFER_CONFIG *buf = xd->cur_buf;
  const ptrdiff_t off = dst - buf->buffers[plane];
  if (stride != buf->strides[plane > 0] || off < 0) {
    fprintf(stderr, "a transform block outside the frame buffer\n");
    exit(1);
  }
  const int w = tx_size_wide[tx_size], h = tx_size_high[tx_size];
  printf("txb %d %d %d %d %d %d %d %d\n", plane, (int)(off % stride), (int)(off / stride), (int)tx_size,
         (int)tx_type, eob, use_ddt, reduced_tx_set);
  int count = 0;
  for (int i = 0; i < tx_size_2d[tx_size]; i++) count += dqcoeff[i] != 0;
  printf("dq %d", count);
  for (int i = 0; i < tx_size_2d[tx_size]; i++)
    if (dqcoeff[i]) printf(" %d:%d", i, dqcoeff[i]);
  printf("\n");
  samples("pred", dst, stride, w, h);
  __real_av2_inverse_transform_block(xd, dqcoeff, plane, tx_type, tx_size, dst, stride, eob, use_ddt,
                                     reduced_tx_set);
  samples("recon", dst, stride, w, h);
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: av2xform <file.obu>\n");
    return 2;
  }
  FILE *in = fopen(argv[1], "rb");
  if (!in) {
    fprintf(stderr, "cannot open %s\n", argv[1]);
    return 2;
  }
  fseek(in, 0, SEEK_END);
  const long n = ftell(in);
  rewind(in);
  uint8_t *data = malloc(n > 0 ? (size_t)n : 1);
  if (!data || fread(data, 1, (size_t)n, in) != (size_t)n) return 2;
  fclose(in);

  avm_codec_ctx_t ctx;
  avm_codec_dec_cfg_t cfg = { 0 };
  cfg.threads = 1;
  if (avm_codec_dec_init(&ctx, avm_codec_av2_dx(), &cfg, 0)) return 1;
  if (avm_codec_decode(&ctx, data, (size_t)n, NULL)) {
    fprintf(stderr, "AVM: %s\n", avm_codec_error_detail(&ctx) ? avm_codec_error_detail(&ctx) : "decode failed");
    return 1;
  }
  avm_codec_iter_t it = NULL;
  if (!avm_codec_get_frame(&ctx, &it)) {
    avm_codec_decode(&ctx, NULL, 0, NULL);
    it = NULL;
    if (!avm_codec_get_frame(&ctx, &it)) {
      fprintf(stderr, "AVM output no frame\n");
      return 1;
    }
  }
  avm_codec_destroy(&ctx);
  return 0;
}
