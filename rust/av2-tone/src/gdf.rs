//! The guided detail filter: gdf_filter_frame (gdf.c) and its kernels
//! (gdf_block.c), the last of AV2's loop filters in scope. It runs on luma
//! alone.
//!
//! GDF reads a guided copy of the luma as CCSO left it (cut to 10 bits) and
//! adds to the luma an expected coding error, looked up per sample. Each 2x2
//! cell gets four Laplacian sums (vertical, horizontal and both diagonals)
//! over the 4x4 window around it, and from them a class. Each sample then
//! forms 22 features: 18 pairs of opposite neighbours' differences from it,
//! each clipped by a per-class alpha, and the cell's four Laplacians. Three
//! weighted sums of those, plus a bias, are quantized to 16 levels each and
//! together index a table of int8 errors, which the frame's scale multiplies.
//!
//! The frame is filtered in stripes 64 rows tall, offset 8 rows up, as loop
//! restoration's are. Above and below its stripe a sample reads the lines
//! save_tile_row_boundary_lines kept: two deblocked rows (before CDEF) where
//! the neighbouring stripe is inside the frame, and the stripe's own
//! outermost row twice at the frame's top and bottom. The first stripe of a
//! tile row below the first, and the last of one above the last, read the
//! guided copy across the tile edge instead. Past the frame's sides, rows
//! repeat their edge samples.
//!
//! AVM runs the AVX2 kernels where the CPU has them, which skip the products
//! the C would take with a zero weight and clip the Laplacian features only
//! to alpha. With AVM's tables (every alpha within 511, every masked weight
//! zero) that computes what the C computes; this port follows the C, with the
//! AVX2's wrapping 32-bit arithmetic where the C's could overflow.
//!
//! Not here, because a key frame in scope never reaches them: lossless
//! segments (refused below, as CDEF refuses them), GDF stopped at tile edges
//! (refused below), and the per-block local flag, which only BRU clears.

use crate::avm_defs::*;
use crate::blk::At;
use crate::error::{Error, Result};
use crate::parse::FrameParse;
use crate::recon::{Event, Plane, Step};

const STRIPE: isize = GDF_TEST_STRIPE_SIZE as isize;
const STRIPE_OFF: isize = GDF_TEST_STRIPE_OFF as isize;
const FEATURES: usize = GDF_OPTS_INP_TOT;
const CLASSES: usize = GDF_TRAIN_CLS_NUM;
const LEVELS: i32 = GDF_NET_LUT_IDX_INTRA_MAX as i32;

/// A luma plane, cut to GDF_TEST_INP_PREC bits.
struct Luma {
    width: isize,
    height: isize,
    data: Vec<i32>,
}

impl Luma {
    fn new(p: &Plane, width: usize, height: usize, shift: u32) -> Result<Luma> {
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                data.push(i32::from(p.get(x, y)?) >> shift);
            }
        }
        Ok(Luma { width: width as isize, height: height as isize, data })
    }
    /// The sample at (x, y), the edges repeated outward.
    fn get(&self, x: isize, y: isize) -> Result<i32> {
        let (x, y) = (x.clamp(0, self.width - 1), y.clamp(0, self.height - 1));
        Ok(*self.data.at((y * self.width + x) as usize)?)
    }
}

/// Which saved row stands in for a line beyond the stripe.
#[derive(Clone, Copy)]
enum Line {
    /// save_deblock_boundary_lines: a row of the frame after deblocking.
    Deblocked(isize),
    /// save_cdef_boundary_lines: a row of the guided copy (after CCSO).
    Guided(isize),
}

/// One stripe's rows as GDF reads them (gdf_setup_reference_lines).
struct Stripe<'a> {
    guided: &'a Luma,
    deblocked: &'a Luma,
    top: isize,
    bottom: isize,
    /// The two lines saved above and below, when the stripe reads them.
    above: Option<[Line; 2]>,
    below: Option<[Line; 2]>,
}

impl Stripe<'_> {
    /// The saved line that stands in for row y, if one does. The six rows
    /// above take the first line five times, then the second; the six below
    /// the first once, then the second.
    fn line(&self, y: isize) -> Option<Line> {
        match (self.above, self.below) {
            (Some(a), _) if y < self.top => Some(if y == self.top - 1 { a[1] } else { a[0] }),
            (_, Some(b)) if y >= self.bottom => Some(if y == self.bottom { b[0] } else { b[1] }),
            _ => None,
        }
    }

    fn get(&self, x: isize, y: isize) -> Result<i32> {
        match self.line(y) {
            Some(Line::Deblocked(r)) => self.deblocked.get(x, r),
            Some(Line::Guided(r)) => self.guided.get(x, r),
            None => self.guided.get(x, y),
        }
    }

    /// The four Laplacians of the sample at (x, y): vertical, horizontal,
    /// and the two diagonals.
    fn laplacians(&self, x: isize, y: isize) -> Result<[u32; 4]> {
        let c = self.get(x, y)? << 1;
        let g = |dx: isize, dy: isize| self.get(x + dx, y + dy);
        Ok([
            (c - g(0, -1)? - g(0, 1)?).unsigned_abs(),
            (c - g(-1, 0)? - g(1, 0)?).unsigned_abs(),
            (c - g(-1, -1)? - g(1, 1)?).unsigned_abs(),
            (c - g(1, -1)? - g(-1, 1)?).unsigned_abs(),
        ])
    }
}

/// gdf_set_lap_and_cls_unit for one 2x2 cell at (x, y): its four Laplacian
/// sums over the 4x4 window from (x - 1, y - 1), and its class.
fn cell(s: &Stripe, x: isize, y: isize, clip_mask: u32) -> Result<([u32; 4], usize)> {
    let mut sums = [0u32; 4];
    for r in 0..4 {
        for c in 0..4 {
            for (sum, l) in sums.iter_mut().zip(s.laplacians(x - 1 + c, y - 1 + r)?) {
                *sum += l;
            }
        }
    }
    for sum in &mut sums {
        *sum &= clip_mask;
    }
    let class = usize::from(sums[GDF_VER] <= sums[GDF_HOR]) | (usize::from(sums[GDF_DIAG0] <= sums[GDF_DIAG1]) << 1);
    Ok((sums, class))
}

/// The frame-level constants gdf_inference_unit and gdf_compensation_unit
/// take.
struct Model<'a> {
    alpha: &'a [u16; FEATURES * CLASSES],
    weight: &'a [i16; FEATURES * CLASSES * GDF_NET_LUT_IDX_NUM],
    bias: &'a [i16; CLASSES * GDF_NET_LUT_IDX_NUM],
    error: &'a [i8; 4096],
    pxl_shift: u32,
    err_shift: u32,
    scale: i32,
    pxl_max: i32,
}

impl Model<'_> {
    /// gdf_inference_unit for the sample at (x, y): its expected error.
    fn error(&self, s: &Stripe, x: isize, y: isize, laps: &[u32; 4], class: usize) -> Result<i8> {
        let rec = s.get(x, y)?;
        let lim = 1i32 << (GDF_TEST_INP_PREC - 1);
        let mut idx = [0i32; GDF_NET_LUT_IDX_NUM];
        for k in 0..FEATURES {
            let off = k * CLASSES + class;
            let a = i32::from(*self.alpha.at(off)?);
            let inp = if k < GDF_NET_INP_REC_NUM {
                let tap = |c: &[[i8; 2]; 18]| -> Result<i32> {
                    let [dy, dx] = *c.at(k)?;
                    Ok(((s.get(x + isize::from(dx), y + isize::from(dy))? - rec) << self.pxl_shift).clamp(-a, a))
                };
                tap(&GDF_COORDS_FWD)? + tap(&GDF_COORDS_BWD)?
            } else {
                let lap = *laps.at(k - GDF_NET_INP_REC_NUM)?;
                (((lap << self.pxl_shift) >> GDF_TRAIN_GRD_SHIFT) as i32).clamp(-a, a)
            };
            let inp = inp.clamp(-lim, lim - 1);
            for (n, v) in idx.iter_mut().enumerate() {
                let w = i32::from(*self.weight.at(off + FEATURES * CLASSES * n)?);
                *v = v.wrapping_add(inp.wrapping_mul(w));
            }
        }
        // GDF_NORM_IDX, as the AVX2 kernel computes it: the magnitude scaled
        // and rounded in 32 bits, then the sign put back.
        let shift = GDF_TEST_INP_PREC - GDF_TRAIN_INP_PREC + GDF_TRAIN_PAR_SCALE_LOG2;
        let scale = LEVELS >> 1;
        let mut table = 0usize;
        for (n, v) in idx.iter().enumerate() {
            let v = v.wrapping_add(i32::from(*self.bias.at(class + CLASSES * n)?));
            let q = (v.unsigned_abs().wrapping_mul(scale as u32).wrapping_add(1 << (shift - 1)) >> shift) as i32;
            let q = if v < 0 { q.wrapping_neg() } else { q };
            let level = q.wrapping_add(LEVELS >> 1).clamp(0, LEVELS - 1) as usize;
            table = table * LEVELS as usize + level;
        }
        Ok(*self.error.at(table)?)
    }

    /// gdf_compensation_unit for one sample.
    fn compensate(&self, v: u16, err: i8) -> u16 {
        let half = if self.err_shift > 0 { 1 << (self.err_shift - 1) } else { 0 };
        // AVM holds the scaled error in an int16_t.
        let res = i32::from((self.scale * i32::from(err)) as i16);
        let res = if res > 0 { (res + half) >> self.err_shift } else { -((-res + half) >> self.err_shift) };
        (res + i32::from(v)).clamp(0, self.pxl_max) as u16
    }
}

impl FrameParse<'_, '_> {
    /// is_gdf_enabled.
    pub(crate) fn gdf_on(&self) -> bool {
        self.h.seq.enable_gdf && !self.h.frame.coded_lossless && self.h.frame.gdf.mode > 0
    }

    /// gdf_get_qp_idx_base, for an intra frame, plus the frame's offset.
    fn gdf_qp_idx(&self) -> usize {
        let bd = self.frame.bit_depth as i32;
        let (base, offset) = (85, 24 * (bd - 8));
        let qp = self.h.frame.quant.base_qindex as i32;
        let avg = [12, 37, 62, 87, 112].iter().take_while(|&&t| qp >= base + t + offset).count() as i32;
        let lo = (avg - (GDF_RDO_QP_NUM as i32 >> 1)).clamp(0, (GDF_TRAIN_QP_NUM - GDF_RDO_QP_NUM) as i32);
        lo as usize + self.h.frame.gdf.pic_qp_idx as usize
    }

    /// The luma tile rows' or columns' (start, end), in samples.
    fn gdf_tile_spans(&self, starts: &[u32], mi_limit: usize) -> Vec<(isize, isize)> {
        let mib_log2 = self.mib_size.trailing_zeros();
        starts
            .windows(2)
            .map(|w| {
                let a = (w.first().copied().unwrap_or(0) as usize) << mib_log2;
                let b = ((w.get(1).copied().unwrap_or(0) as usize) << mib_log2).min(mi_limit);
                ((a * MI_SIZE) as isize, (b * MI_SIZE) as isize)
            })
            .collect()
    }

    /// gdf_filter_frame for an intra frame, single-threaded. `deblocked` is
    /// the luma after deblocking, before CDEF.
    pub(crate) fn gdf(&mut self, deblocked: &Plane) -> Result<()> {
        if self.h.seq.disable_loopfilters_across_tiles {
            return Err(Error::Unsupported("GDF stopped at tile edges"));
        }
        if self.has_lossless_segment {
            return Err(Error::Unsupported("GDF beside lossless blocks"));
        }
        let g = self.h.frame.gdf.clone();
        let bd = self.frame.bit_depth;
        let (w, h) = (self.f.mi_cols * MI_SIZE, self.f.mi_rows * MI_SIZE);
        let in_shift = bd.saturating_sub(GDF_TEST_INP_PREC as u32);
        let guided = Luma::new(self.frame.plane(0)?, w, h, in_shift)?;
        let deblocked = Luma::new(deblocked, w, h, in_shift)?;
        let qp = self.gdf_qp_idx();
        let pxl_shift = GDF_TEST_INP_PREC as u32 - bd.min(GDF_TEST_INP_PREC as u32);
        let model = Model {
            alpha: GDF_INTRA_ALPHA.at(qp)?,
            weight: GDF_INTRA_WEIGHT.at(qp)?,
            bias: GDF_INTRA_BIAS.at(qp)?,
            error: GDF_INTRA_ERROR.at(qp)?,
            pxl_shift,
            err_shift: (GDF_RDO_SCALE_NUM_LOG2 as u32 + GDF_TEST_INP_PREC as u32)
                .checked_sub(bd)
                .ok_or(Error::Unsupported("GDF above 12 bits"))?,
            scale: g.pic_scale_idx as i32 + 1,
            pxl_max: (1 << bd) - 1,
        };
        let clip_mask = (1u32 << (16 - pxl_shift)) - 1;
        let t = &self.h.frame.tiles;
        let rows = self.gdf_tile_spans(&t.row_start_sb, self.f.mi_rows);
        let cols = self.gdf_tile_spans(&t.col_start_sb, self.f.mi_cols);
        let bs = g.block_size as isize;
        let num_w = g.block_num_w as usize;
        let mut blk_idx = 0usize;
        let mut stripe0 = 0isize;
        for (tr, &(top, bottom)) in rows.iter().enumerate() {
            let th = bottom - top;
            let vert_blks = 1 + (th - 1) / bs;
            let (mut y_pos, mut blk_h) = (-STRIPE_OFF, 0);
            while y_pos < th {
                // The rows the 8-row offset pushes past the last block reuse
                // its flags.
                if blk_h == vert_blks {
                    blk_idx = blk_idx.checked_sub(num_w).ok_or(Error::Invalid("GDF block index"))?;
                }
                let mut blk_stripe = 0;
                for &(left, right) in &cols {
                    let tw = right - left;
                    let mut x_pos = 0;
                    while x_pos < tw {
                        let on = g.mode == 1 || *self.gdf_flags.at(blk_idx)?;
                        blk_stripe = 0;
                        let mut v_pos = y_pos;
                        while v_pos < y_pos + bs && v_pos < th {
                            let stripe = stripe0 + blk_stripe;
                            let (i_min, i_max) = (v_pos.max(0) + top, (v_pos + STRIPE).min(th) + top);
                            let first_of_tile = v_pos == -STRIPE_OFF && tr != 0;
                            let last_of_tile = v_pos + STRIPE >= th && tr != rows.len() - 1;
                            let s = Stripe {
                                guided: &guided,
                                deblocked: &deblocked,
                                top: i_min,
                                bottom: i_max,
                                above: (!first_of_tile).then(|| {
                                    if stripe > 0 {
                                        [Line::Deblocked(i_min - 2), Line::Deblocked(i_min - 1)]
                                    } else {
                                        [Line::Guided(i_min); 2]
                                    }
                                }),
                                below: (!last_of_tile).then(|| {
                                    if i_max < h as isize {
                                        [Line::Deblocked(i_max), Line::Deblocked(i_max + 1)]
                                    } else {
                                        [Line::Guided(i_max - 1); 2]
                                    }
                                }),
                            };
                            let mut u_pos = x_pos;
                            while on && u_pos < x_pos + bs && u_pos < tw {
                                let (j_min, j_max) = (u_pos + left, (u_pos + STRIPE).min(tw) + left);
                                self.gdf_unit(&s, &model, clip_mask, (i_min, i_max), (j_min, j_max))?;
                                u_pos += STRIPE;
                            }
                            v_pos += STRIPE;
                            blk_stripe += 1;
                        }
                        blk_idx += 1;
                        x_pos += bs;
                    }
                }
                stripe0 += blk_stripe;
                y_pos += bs;
                blk_h += 1;
            }
        }
        for plane in 0..self.num_planes() {
            let (sx, sy) = self.ss(plane);
            self.emit(Event {
                step: Step::Gdf,
                plane: plane as u8,
                x: 0,
                y: 0,
                w: (w >> sx) as u32,
                h: (h >> sy) as u32,
                what: "gdf",
                built: true,
            })?;
        }
        Ok(())
    }

    /// One unit of a stripe: gdf_block_adjust_and_validate, then the
    /// Laplacians and classes, the inference and the compensation.
    fn gdf_unit(
        &mut self,
        s: &Stripe,
        model: &Model,
        clip_mask: u32,
        (i_min, i_max): (isize, isize),
        (j_min, j_max): (isize, isize),
    ) -> Result<()> {
        let (i_min, i_max) = ((i_min + 1) & !1, i_max & !1);
        let (j_min, j_max) = ((j_min + 1) & !1, j_max & !1);
        if i_max <= i_min || j_max <= j_min {
            return Ok(());
        }
        let out = self.frame.plane_mut(0)?;
        for cy in (i_min..i_max).step_by(2) {
            for cx in (j_min..j_max).step_by(2) {
                let (laps, class) = cell(s, cx, cy, clip_mask)?;
                for y in cy..cy + 2 {
                    for x in cx..cx + 2 {
                        let err = model.error(s, x, y, &laps, class)?;
                        let (ux, uy) = (x as usize, y as usize);
                        out.set(ux, uy, model.compensate(out.get(ux, uy)?, err))?;
                    }
                }
            }
        }
        Ok(())
    }
}
