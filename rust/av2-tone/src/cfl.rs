//! Chroma from luma: the CFL path through av2_predict_intra_block_facade
//! (reconintra.c) and cfl.c. A chroma block is DC-predicted, then each
//! sample moves by alpha times the co-located luma's difference from the
//! luma along the block's top and left edges.
//!
//! Alpha is either signalled (cfl_idx 0) or derived from up to 8 pairs of
//! neighbouring luma and chroma samples (CFL_DERIVED_ALPHA). The third form,
//! MHCCP (CFL_MULTI_PARAM), instead fits a 3-tap filter (one luma sample, its
//! square, and a constant) to a window of neighbouring samples by Gaussian
//! elimination in AVM's 16-bit fixed point, and applies it to the luma.
//!
//! AVM keeps the downsampled luma in buffers CFL_BUF_LINE wide; the code
//! here uses the same layout.

use crate::avm_defs::*;
use crate::blk::{At, t};
use crate::block::{Mi, Xd};
use crate::error::{Error, Result};
use crate::parse::FrameParse;

const LINE: usize = CFL_BUF_LINE;

/// resolve_divisor_32_CfL: about (n << shift) / d, saturated to
/// (2 << shift) - 1 in magnitude.
fn divide(n: i32, d: i32, shift: i32) -> Result<i32> {
    let (neg, n) = (n < 0, n.unsigned_abs() as i32);
    if n == 0 || d <= 0 {
        return Ok(0);
    }
    let msb = |v: i32| 31 - (v as u32).leading_zeros() as i32;
    let (shift_n, shift_d) = (msb(n), msb(d));
    let bits = DIV_LUT_BITS as i32;
    let round = |v: i32, s: i32| (v + (1 << (s - 1))) >> s;
    let e_d = d - (1 << shift_d);
    let f_d = if shift_d > bits { round(e_d, shift_d - bits) } else { e_d << (bits - shift_d) };
    let f_n = if shift_n > bits { round(n, shift_n - bits) } else { n << (bits - shift_n) };
    let shift_add = shift_d - shift_n - shift;
    let cap = (2 << shift) - 1;
    let mut ret = if shift_add <= 1 {
        let shift0 = DIV_LUT_PREC_BITS as i32 + bits + shift_add;
        if shift0 >= 0 { (i32::from(*DIV_LUT.at(f_d as usize)?) * f_n) >> shift0 } else { cap }
    } else {
        0
    };
    if ret >= cap {
        ret = cap;
    }
    Ok(if neg { -ret } else { ret })
}

/// derive_linear_parameters_alpha.
pub(crate) fn linear_alpha(sum_x: i32, sum_y: i32, sum_xx: i32, sum_xy: i32, count: i32, shift: i32) -> Result<i32> {
    if count == 0 {
        return Ok(0);
    }
    let der = sum_xx.wrapping_sub((i64::from(sum_x) * i64::from(sum_x) / i64::from(count)) as i32);
    let nor = sum_xy.wrapping_sub((i64::from(sum_x) * i64::from(sum_y) / i64::from(count)) as i32);
    if der == 0 || nor == 0 {
        return Ok(0);
    }
    // The C returns int16_t.
    Ok(i32::from(divide(nor, der, shift)? as i16))
}

/// resolve_divisor_32 (warped_motion.h).
fn resolve_divisor(d: u32) -> Result<(i32, u32)> {
    let shift = 31 - d.leading_zeros();
    let bits = DIV_LUT_BITS as u32;
    let e = d - (1 << shift);
    let f = if shift > bits { (e + (1 << (shift - bits - 1))) >> (shift - bits) } else { e << (bits - shift) };
    Ok((i32::from(*DIV_LUT.at(f as usize)?), shift + DIV_LUT_PREC_BITS as u32))
}

/// The CFL context: CFL_CTX's buffers, rebuilt for each chroma plane as
/// the facade rebuilds them.
struct Cfl {
    /// recon_buf_q3: the co-located luma, downsampled to chroma, in 1/8.
    recon: Vec<u16>,
    buf_width: usize,
    buf_height: usize,
    /// recon_yuv_buf_above and _left: [0] downsampled luma, [plane] chroma.
    above: [[u16; 2 * LINE]; 3],
    left: [[u16; 2 * LINE]; 3],
    avg_l: i32,
}

impl FrameParse<'_, '_> {
    fn luma(&self, x: isize, y: isize) -> Result<i32> {
        match (usize::try_from(x), usize::try_from(y)) {
            (Ok(x), Ok(y)) => Ok(i32::from(self.frame.plane(0)?.get(x, y)?)),
            _ => Err(Error::Invalid("CFL luma sample outside the frame")),
        }
    }

    /// The CFL part of av2_predict_intra_block_facade, after the chroma DC
    /// prediction already in `pred` (w x h, row by row). Returns false for a
    /// form not built yet.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_cfl(
        &self,
        xd: &Xd,
        m: &Mi,
        plane: usize,
        blk_row: usize,
        blk_col: usize,
        tx: usize,
        x0: usize,
        y0: usize,
        pred: &mut [u16],
    ) -> Result<bool> {
        let s = &self.h.seq;
        let bd = s.bit_depth;
        let (sx, sy) = self.ss(1);
        if sx == 0 && sy == 1 {
            // cfl_store stores 4:4:0 luma through the 4:4:4 path while
            // sizing the buffer for subsampled rows; nothing here writes it.
            return Err(Error::Unsupported("4:4:0 chroma from luma"));
        }
        let filter = s.cfl_ds_filter_index;
        // get_bsize_base for chroma: the block's luma size.
        let cb = if self.tree_type == SHARED_PART { m.chroma_ref.bsize_base } else { m.sb_type[1] };
        let (bw, bh) = (t(&BLOCK_SIZE_WIDE, cb)?, t(&BLOCK_SIZE_HIGH, cb)?);
        let (base_r, base_c) = (m.chroma_ref.mi_row_base, m.chroma_ref.mi_col_base);
        let mut c = Cfl {
            recon: vec![0; LINE * LINE],
            buf_width: 0,
            buf_height: 0,
            above: [[0; 2 * LINE]; 3],
            left: [[0; 2 * LINE]; 3],
            avg_l: 0,
        };
        self.cfl_store(
            xd,
            &mut c,
            (base_c << MI_SIZE_LOG2) as isize,
            (base_r << MI_SIZE_LOG2) as isize,
            bw,
            bh,
            filter,
        )?;

        let row_start = (base_r + (blk_row << sy)) << MI_SIZE_LOG2;
        let top_sb = row_start % t(&BLOCK_SIZE_HIGH, self.sb_size)? == 0;
        let (row, col) = (blk_row << sy, blk_col << sx);
        if m.cfl_idx == CFL_MULTI_PARAM {
            self.predict_mhccp(xd, m, plane, row, col, tx, x0, y0, top_sb, pred)?;
            return Ok(true);
        }
        let have_top = row > 0 || xd.chroma_up_available;
        let have_left = col > 0 || xd.chroma_left_available;
        self.fetch_neighbor_luma(&mut c, m, row, col, top_sb, bw, bh, have_top, have_left, filter)?;
        let (w, h) = (t(&TX_SIZE_WIDE, tx)?, t(&TX_SIZE_HIGH, tx)?);
        calc_luma_dc(&mut c, w, h, blk_row > 0 || xd.chroma_up_available, blk_col > 0 || xd.chroma_left_available, bd)?;

        let alpha = if m.cfl_idx == CFL_DERIVED_ALPHA {
            let (ht, hl) = (blk_row > 0 || xd.chroma_up_available, blk_col > 0 || xd.chroma_left_available);
            self.fetch_neighbor_chroma(&mut c, plane, x0, y0, w, h, ht, hl, bd)?;
            derive_alpha(&c, plane, w, h, ht, hl)?
        } else {
            alpha_from_index(m.cfl_alpha_idx, m.cfl_alpha_signs, plane - 1) << CFL_ADD_BITS_ALPHA
        };

        // cfl_compute_parameters_alt and av2_cfl_predict_hbd.
        pad(&mut c, w, h)?;
        let max = (1i32 << bd) - 1;
        for r in 0..h {
            for col in 0..w {
                // subtract_average_neighbor keeps the difference as int16_t.
                let ac = i32::from((i32::from(*c.recon.at(r * LINE + col)?) - c.avg_l) as i16);
                let v = alpha * ac;
                let n = 6 + CFL_ADD_BITS_ALPHA as u32;
                let scaled = if v < 0 { -((-v + (1 << (n - 1))) >> n) } else { (v + (1 << (n - 1))) >> n };
                let d = pred.at_mut(r * w + col)?;
                *d = (scaled + i32::from(*d)).clamp(0, max) as u16;
            }
        }
        Ok(true)
    }

    /// cfl_store with row and col 0: the luma under the whole chroma block,
    /// downsampled by the sequence's filter, from (x, y) in luma.
    #[allow(clippy::too_many_arguments)]
    fn cfl_store(
        &self,
        xd: &Xd,
        c: &mut Cfl,
        x: isize,
        y: isize,
        width: usize,
        height: usize,
        filter: u32,
    ) -> Result<()> {
        let (sx, sy) = self.ss(1);
        c.buf_width = width >> sx;
        c.buf_height = height >> sy;
        if self.tree_type == CHROMA_PART {
            if xd.mb_to_right_edge < 0 {
                c.buf_width = (c.buf_width as i64 + (xd.mb_to_right_edge >> (3 + sx))) as usize;
            }
            if xd.mb_to_bottom_edge < 0 {
                c.buf_height = (c.buf_height as i64 + (xd.mb_to_bottom_edge >> (3 + sy))) as usize;
            }
        }
        let px = |i: isize, j: isize| self.luma(x + i, y + j);
        for j in (0..height as isize).step_by(1 + sy) {
            let out_row = (j as usize >> sy) * LINE;
            for i in (0..width as isize).step_by(1 + sx) {
                let v = match (sx, sy, filter) {
                    (0, 0, _) => px(i, j)? << 3,
                    (1, 0, 1) => (px((i & -64).max(i - 1), j)? + 2 * px(i, j)? + px(i + 1, j)?) << 1,
                    (1, 0, 2) => px(i, j)? << 3,
                    (1, 0, _) => (px(i, j)? + px(i + 1, j)?) << 2,
                    (_, _, 1) => {
                        let l = (i & -64).max(i - 1);
                        px(l, j)?
                            + 2 * px(i, j)?
                            + px(i + 1, j)?
                            + px(l, j + 1)?
                            + 2 * px(i, j + 1)?
                            + px(i + 1, j + 1)?
                    }
                    (_, _, 2) => {
                        let top = if j & 63 == 0 { j } else { j - 1 };
                        px((i & -64).max(i - 1), j)? + 4 * px(i, j)? + px(i + 1, j)? + px(i, top)? + px(i, j + 1)?
                    }
                    _ => (px(i, j)? + px(i + 1, j)? + px(i, j + 1)? + px(i + 1, j + 1)?) << 1,
                };
                *c.recon.at_mut(out_row + (i as usize >> sx))? = v as u16;
            }
        }
        Ok(())
    }

    /// cfl_implicit_fetch_neighbor_luma: the downsampled luma just above and
    /// left of the chroma block (row and col in luma 4x4s).
    #[allow(clippy::too_many_arguments)]
    fn fetch_neighbor_luma(
        &self,
        c: &mut Cfl,
        m: &Mi,
        row: usize,
        col: usize,
        top_sb: bool,
        width: usize,
        height: usize,
        have_top: bool,
        have_left: bool,
        filter: u32,
    ) -> Result<()> {
        let (sx, sy) = self.ss(1);
        let x = ((m.chroma_ref.mi_col_base + col) << MI_SIZE_LOG2) as isize;
        let y = ((m.chroma_ref.mi_row_base + row) << MI_SIZE_LOG2) as isize;
        let px = |i: isize, j: isize| self.luma(x + i, y + j);
        let (fw, fh) = aligned_size(self);
        let mid = ((1u32 << self.h.seq.bit_depth) >> 1) as u16;
        if have_top {
            let (top_off, bot_off) = (2 - isize::from(top_sb), 1 - isize::from(top_sb));
            let out = c.above.at_mut(0)?;
            match (sx, sy) {
                (1, 1) => {
                    for i in (0..width as isize).step_by(2) {
                        let (r, b) = (-top_off, -top_off + bot_off);
                        let v = match filter {
                            1 => {
                                px((i - 1).max(0), r)?
                                    + 2 * px(i, r)?
                                    + px(i + 1, r)?
                                    + px(i + (-i).max(-1), b)?
                                    + 2 * px(i, b)?
                                    + px(i + 1, b)?
                            }
                            2 => {
                                let top = if top_sb { r } else { r - 1 };
                                px((i - 1).max(0), r)? + 4 * px(i, r)? + px(i + 1, r)? + px(i, top)? + px(i, b)?
                            }
                            _ => (px(i, r)? + px(i + 1, r)? + px(i, b)? + px(i + 1, b)?) << 1,
                        };
                        *out.at_mut(i as usize >> 1)? = v as u16;
                    }
                }
                (1, 0) => {
                    for i in (0..width as isize).step_by(2) {
                        let v = match filter {
                            1 => (px((i - 1).max(0), -1)? + 2 * px(i, -1)? + px(i + 1, -1)?) << 1,
                            2 => px(i, -1)? << 3,
                            _ => (px(i, -1)? + px(i + 1, -1)?) << 2,
                        };
                        *out.at_mut(i as usize >> 1)? = v as u16;
                    }
                }
                _ => {
                    for i in 0..width as isize {
                        *out.at_mut(i as usize)? = (px(i, -1)? << 3) as u16;
                    }
                }
            }
            let col_start = x as usize;
            let n = width >> sx;
            if col_start >= fw {
                out.get_mut(..n).ok_or(Error::Invalid("CFL edge"))?.fill(mid);
            } else if col_start + width > fw {
                let keep = width - (col_start + width - fw);
                for i in keep >> sx..n {
                    *out.at_mut(i)? = *out.at(i - 1)?;
                }
            }
        }
        if have_left {
            let out = c.left.at_mut(0)?;
            match (sx, sy) {
                (1, 1) => {
                    for j in (0..height as isize).step_by(2) {
                        let v = match filter {
                            1 => {
                                px(-3, j)?
                                    + 2 * px(-2, j)?
                                    + px(-1, j)?
                                    + px(-3, j + 1)?
                                    + 2 * px(-2, j + 1)?
                                    + px(-1, j + 1)?
                            }
                            2 => {
                                let top = if j == 0 { j } else { j - 1 };
                                px(-3, j)? + 4 * px(-2, j)? + px(-1, j)? + px(-2, top)? + px(-2, j + 1)?
                            }
                            _ => (px(-2, j)? + px(-1, j)? + px(-2, j + 1)? + px(-1, j + 1)?) << 1,
                        };
                        *out.at_mut(j as usize >> 1)? = v as u16;
                    }
                }
                (1, 0) => {
                    for j in 0..height as isize {
                        let v = match filter {
                            1 => (px(-3, j)? + 2 * px(-2, j)? + px(-1, j)?) << 1,
                            2 => px(-2, j)? << 3,
                            _ => (px(-2, j)? + px(-1, j)?) << 2,
                        };
                        *out.at_mut(j as usize)? = v as u16;
                    }
                }
                _ => {
                    for j in 0..height as isize {
                        *out.at_mut(j as usize)? = (px(-1, j)? << 3) as u16;
                    }
                }
            }
            let row_start = y as usize;
            let n = height >> sy;
            if row_start >= fh {
                out.get_mut(..n).ok_or(Error::Invalid("CFL edge"))?.fill(mid);
            } else if row_start + height > fh {
                let keep = height - (row_start + height - fh);
                for j in keep >> sy..n {
                    *out.at_mut(j)? = *out.at(j - 1)?;
                }
            }
        }
        Ok(())
    }

    /// cfl_implicit_fetch_neighbor_chroma: the plane's reconstructed samples
    /// just above and left of the block at (x0, y0).
    #[allow(clippy::too_many_arguments)]
    fn fetch_neighbor_chroma(
        &self,
        c: &mut Cfl,
        plane: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        have_top: bool,
        have_left: bool,
        bd: u32,
    ) -> Result<()> {
        let p = self.frame.plane(plane)?;
        let (sx, sy) = self.ss(plane);
        if (have_top && y0 == 0) || (have_left && x0 == 0) {
            return Err(Error::Invalid("CFL chroma neighbour outside the frame"));
        }
        let (aw, ah) = aligned_size(self);
        let (pic_w, pic_h) = (aw >> sx, ah >> sy);
        let mid = ((1u32 << bd) >> 1) as u16;
        if have_top {
            let out = c.above.at_mut(plane)?;
            for i in 0..w {
                *out.at_mut(i)? = p.get(x0 + i, y0 - 1)?;
            }
            if x0 >= pic_w {
                out.get_mut(..w).ok_or(Error::Invalid("CFL edge"))?.fill(mid);
            } else if x0 + w > pic_w {
                for i in w - (x0 + w - pic_w)..w {
                    *out.at_mut(i)? = *out.at(i - 1)?;
                }
            }
        }
        if have_left {
            let out = c.left.at_mut(plane)?;
            for j in 0..h {
                *out.at_mut(j)? = p.get(x0 - 1, y0 + j)?;
            }
            if y0 >= pic_h {
                out.get_mut(..h).ok_or(Error::Invalid("CFL edge"))?.fill(mid);
            } else if y0 + h > pic_h {
                for j in h - (y0 + h - pic_h)..h {
                    *out.at_mut(j)? = *out.at(j - 1)?;
                }
            }
        }
        Ok(())
    }
}

/// pd->dst.width and height for luma: the frame buffer's size, which AVM
/// rounds up to a multiple of 8 (avm_realloc_frame_buffer), not the frame's.
/// Chroma's is this shifted down.
fn aligned_size(fp: &FrameParse<'_, '_>) -> (usize, usize) {
    let align = |n: u32| (n as usize + 7) & !7;
    (align(fp.h.frame.width), align(fp.h.frame.height))
}

/// cfl_calc_luma_dc: the average of the neighbouring downsampled luma,
/// every other sample along a side longer than 32.
fn calc_luma_dc(c: &mut Cfl, w: usize, h: usize, have_top: bool, have_left: bool, bd: u32) -> Result<()> {
    let (mut sum, mut count) = (0i32, 0u32);
    if have_top {
        for i in (0..w).step_by(if w > 32 { 2 } else { 1 }) {
            sum += i32::from(*c.above.at(0)?.at(i)?);
            count += 1;
        }
    }
    if have_left {
        for i in (0..h).step_by(if h > 32 { 2 } else { 1 }) {
            sum += i32::from(*c.left.at(0)?.at(i)?);
            count += 1;
        }
    }
    c.avg_l = if count > 0 {
        let (scale, shift) = resolve_divisor(count)?;
        let scale = i32::from(scale as u16);
        let val = ((sum * scale + ((1 << shift) >> 1)) >> shift) as u16;
        i32::from(val.min(((1u32 << (bd + 3)) - 1) as u16))
    } else {
        8 << (bd - 1)
    };
    Ok(())
}

/// cfl_derive_implicit_scaling_factor: alpha from a least-squares fit of
/// up to 8 neighbouring (luma, chroma) pairs.
fn derive_alpha(c: &Cfl, plane: usize, w: usize, h: usize, have_top: bool, have_left: bool) -> Result<i32> {
    let n = NUM_REF_SAM_CFL;
    let (mut up, mut left) = if have_top && have_left {
        if w > h * 2 {
            (n, 0)
        } else if h > w * 2 {
            (0, n)
        } else {
            (n >> 1, n >> 1)
        }
    } else {
        (if have_top { n } else { 0 }, if have_left { n } else { 0 })
    };
    up = up.min(w);
    left = left.min(h);
    let (mut count, mut sx, mut sy, mut sxy, mut sxx) = (0i32, 0i32, 0i32, 0i32, 0i32);
    let mut add = |l: u16, ch: u16| {
        let x = i32::from(l >> 3);
        let y = i32::from(ch);
        sx += x;
        sy += y;
        sxy += x * y;
        sxx += x * x;
        count += 1;
    };
    for (num, len, luma, chroma) in
        [(up, w, c.above.at(0)?, c.above.at(plane)?), (left, h, c.left.at(0)?, c.left.at(plane)?)]
    {
        if let Some(step) = len.checked_div(num) {
            let step = step.max(1);
            let start = if step == 1 { 0 } else { step >> 1 };
            for i in (start..len).step_by(step) {
                add(*luma.at(i)?, *chroma.at(i)?);
            }
        }
    }
    linear_alpha(sx, sy, sxx, sxy, count, 3 + CFL_ADD_BITS_ALPHA as i32)
}

/// cfl_idx_to_alpha: a signalled alpha, in 1/8.
fn alpha_from_index(idx: usize, joint_sign: usize, pred: usize) -> i32 {
    let js = joint_sign as i32;
    let sign_u = ((js + 1) * 11) >> 5;
    let sign = if pred == 0 { sign_u } else { (js + 1) - CFL_SIGNS as i32 * sign_u };
    if sign == CFL_SIGN_ZERO as i32 {
        return 0;
    }
    let abs = if pred == 0 {
        (idx >> CFL_ALPHABET_SIZE_LOG2) as i32
    } else {
        (idx & ((1 << CFL_ALPHABET_SIZE_LOG2) - 1)) as i32
    };
    if sign == CFL_SIGN_POS as i32 { abs + 1 } else { -abs - 1 }
}

/// cfl_pad: luma past the frame's edge repeats the last stored column, then
/// the last row.
fn pad(c: &mut Cfl, width: usize, height: usize) -> Result<()> {
    let dw = width as isize - c.buf_width as isize;
    let dh = height as isize - c.buf_height as isize;
    if dw > 0 {
        let rows = (height as isize - dh).max(0) as usize;
        for j in 0..rows.min(LINE) {
            let v = *c.recon.at(j * LINE + c.buf_width - 1)?;
            c.recon.get_mut(j * LINE + c.buf_width..j * LINE + width).ok_or(Error::Invalid("CFL pad"))?.fill(v);
        }
        c.buf_width = width;
    }
    if dh > 0 {
        for j in c.buf_height..height {
            for i in 0..width {
                *c.recon.at_mut(j * LINE + i)? = *c.recon.at((j - 1) * LINE + i)?;
            }
        }
        c.buf_height = height;
    }
    Ok(())
}

// ---- MHCCP -----------------------------------------------------------------

/// MHCCP_NUM_PARAMS.
const N: usize = MHCCP_NUM_PARAMS;
/// mhccp_ref_buf_q3's stride (CFL_BUF_LINE * 2).
const REF_STRIDE: usize = 2 * LINE;
/// LINE_NUM + 1: how many lines of neighbours MHCCP reads (in chroma).
const LINES: usize = LINE_NUM + 1;

/// mul_fixed32_adapt: (a * b) >> shift rounded half away from zero, with a
/// and b first shifted down just enough that the product fits 29 bits.
fn mul_fixed(a: i32, b: i32, shift: i32) -> i32 {
    let bits = |v: i32| 32 - (v.unsigned_abs() | 1).leading_zeros() as i32;
    const LIMIT: i32 = 29;
    let need = (bits(a) + bits(b) - LIMIT).max(0);
    let (s1, s2) = (need >> 1, need - (need >> 1));
    let adj = shift - (s1 + s2);
    let prod = (a >> s1).wrapping_mul(b >> s2);
    if adj <= 0 {
        return prod;
    }
    if adj > LIMIT {
        return 0;
    }
    let bias = 1u32 << (adj - 1);
    if prod >= 0 {
        ((prod as u32 + bias) >> adj) as i32
    } else {
        -(((prod.wrapping_neg() as u32).wrapping_add(bias) >> adj) as i32)
    }
}

/// get_division_scale_shift: a reciprocal of `denom` as a piecewise
/// quadratic, in MHCCP_DECIM_BITS, with its shift.
fn division_scale_shift(denom: u32) -> Result<(i32, i32)> {
    const W: [i32; 8] = [214, 153, 113, 86, 67, 53, 43, 35];
    const O: [i32; 8] = [4822, 5952, 6624, 6792, 6408, 5424, 3792, 1466];
    const B: [i32; 8] = [12784, 12054, 11670, 11583, 11764, 12195, 12870, 13782];
    const PREC: i32 = 14;
    let shift = if denom == 0 { 0 } else { 31 - denom.leading_zeros() as i32 };
    let delta = shift - PREC;
    let norm = if delta >= 0 {
        let bias = if delta > 0 { 1u32 << (delta - 1) } else { 0 };
        (denom.wrapping_add(bias) >> delta) as i32
    } else {
        (denom << -delta) as i32
    };
    let norm = norm.clamp(1, (1 << (PREC + 1)) - 1) & ((1 << PREC) - 1);
    let index = (norm >> (PREC - 3)) as usize;
    let (w, o, b) = (*W.at(index)?, *O.at(index)?, *B.at(index)?);
    let d2 = norm - o;
    let scale = ((w * ((d2 * d2) >> PREC)) >> 8) - (d2 >> 1) + b;
    Ok((scale << (MHCCP_DECIM_BITS as i32 - PREC), shift))
}

/// gauss_elimination_mhccp: solves (A + reg I) x = y, A symmetric with its
/// upper triangle given (row-major, N x N), in the 16-bit fixed point AVM
/// uses throughout. The system is N x (N + 1), y in the last column.
fn gauss(a: &[i32; N * N], y: &[i32; N], bd: u32) -> Result<[i32; N]> {
    let decim = MHCCP_DECIM_BITS as i32;
    let reg = 2i32 << (bd - 8);
    let w = N + 1;
    let mut c = [0i32; N * (N + 1)];
    for i in 0..N {
        for j in 0..N {
            *c.at_mut(i * w + j)? = if j >= i { *a.at(i * N + j)? } else { *a.at(j * N + i)? };
        }
        let d = c.at_mut(i * w + i)?;
        *d = d.wrapping_add(reg);
        *c.at_mut(i * w + N)? = *y.at(i)?;
    }
    for i in 0..N {
        let diag = c.at(i * w + i)?.unsigned_abs().max(1);
        let (scale, shift) = division_scale_shift(diag)?;
        for j in i + 1..=N {
            let v = c.at_mut(i * w + j)?;
            *v = mul_fixed(*v, scale, shift);
        }
        for j in i + 1..N {
            let factor = *c.at(j * w + i)?;
            for k in i + 1..=N {
                let d = mul_fixed(factor, *c.at(i * w + k)?, decim);
                let v = c.at_mut(j * w + k)?;
                *v = v.wrapping_sub(d);
            }
        }
    }
    let mut x = [0i32; N];
    for i in (0..N).rev() {
        let mut v = *c.at(i * w + N)?;
        for j in i + 1..N {
            v = v.wrapping_sub(mul_fixed(*c.at(i * w + j)?, *x.at(j)?, decim));
        }
        *x.at_mut(i)? = v;
    }
    Ok(x)
}

/// NON_LINEAR: (v * v + mid) >> bd.
fn non_linear(v: i32, mid: i32, bd: u32) -> i32 {
    (v * v + mid) >> bd
}

impl FrameParse<'_, '_> {
    /// The MHCCP form of the facade: the luma and chroma reference windows
    /// (mhccp_implicit_fetch_neighbor_luma and _chroma), the filter fit
    /// (av2_mhccp_derive_multi_param_hv) and the prediction
    /// (mhccp_predict_hv_hbd), which replaces the DC block in `pred`.
    #[allow(clippy::too_many_arguments)]
    fn predict_mhccp(
        &self,
        xd: &Xd,
        m: &Mi,
        plane: usize,
        row: usize,
        col: usize,
        tx: usize,
        x0: usize,
        y0: usize,
        top_sb: bool,
        pred: &mut [u16],
    ) -> Result<()> {
        let bd = self.h.seq.bit_depth;
        let filter = self.h.seq.cfl_ds_filter_index;
        let (sx, sy) = self.ss(1);
        let (tw, th) = (t(&TX_SIZE_WIDE, tx)?, t(&TX_SIZE_HIGH, tx)?);
        let (width, height) = (tw << sx, th << sy);
        let have_top = row > 0 || xd.chroma_up_available;
        let have_left = col > 0 || xd.chroma_left_available;
        let (base_r, base_c) = (m.chroma_ref.mi_row_base, m.chroma_ref.mi_col_base);
        let tile = self.tile;
        // In luma lines.
        let lines = |have: bool, base: usize, start: usize, ss: usize| -> usize {
            if !have {
                0
            } else if (base as i64) - ((LINES >> (MI_SIZE_LOG2 >> ss)) as i64) < start as i64 {
                (base - start) << MI_SIZE_LOG2
            } else {
                LINES << ss
            }
        };
        let mut above = lines(have_top, base_r, tile.mi_row_start, sy);
        let mut left = lines(have_left, base_c, tile.mi_col_start, sx);

        let init_bsize = m.sb_type[1];
        let (mi_wide, mi_high) = (t(&MI_SIZE_WIDE, init_bsize)? as i64, t(&MI_SIZE_HIGH, init_bsize)? as i64);
        let bsize = if sx > 0 || sy > 0 { m.chroma_ref.bsize_base } else { init_bsize };
        let (wpx, hpx) = (t(&BLOCK_SIZE_WIDE, bsize)? as i64, t(&BLOCK_SIZE_HIGH, bsize)? as i64);
        let (tx_col, tx_row) = (base_c + col, base_r + row);
        let lshift = |v: i64, s: usize| if v >= 0 { v << s } else { -((-v) << s) };
        let xr = lshift(tile.mi_col_end as i64 - xd.mi_col as i64 - mi_wide, 2 - sx)
            + ((wpx - (col << MI_SIZE_LOG2) as i64 - width as i64) >> sx);
        let yd = lshift(tile.mi_row_end as i64 - xd.mi_row as i64 - mi_high, 2 - sy)
            + ((hpx - (row << MI_SIZE_LOG2) as i64 - height as i64) >> sy);
        let right_available = tx_col + (width >> MI_SIZE_LOG2) < tile.mi_col_end;
        let bottom_available = yd > 0 && tx_row + (height >> MI_SIZE_LOG2) < tile.mi_row_end;
        let altered = bsize != init_bsize;
        let mut px_tr = 0;
        let have_tr = self.has_top_right(
            m,
            bsize,
            base_r,
            base_c,
            have_top,
            right_available,
            tx,
            0,
            (sx, sy),
            row,
            col,
            xr,
            &mut px_tr,
            altered,
        )?;
        let mut px_bl = 0;
        let have_bl = self.has_bottom_left(
            m,
            bsize,
            base_r,
            base_c,
            bottom_available,
            have_left,
            tx,
            0,
            (sx, sy),
            row,
            col,
            yd,
            &mut px_bl,
            altered,
        )?;

        let extra_w = if have_tr && width > 4 { (px_tr << sx).min(width) } else { 0 };
        let mut ref_w = (left + width + extra_w).min(128);
        if (tx_col << MI_SIZE_LOG2) + width + extra_w >= tile.mi_col_end << MI_SIZE_LOG2 {
            ref_w = ((tile.mi_col_end << MI_SIZE_LOG2) + left).saturating_sub(tx_col << MI_SIZE_LOG2);
        }
        let extra_h = if have_bl && height > 4 { (px_bl << sy).min(height) } else { 0 };
        let mut ref_h = (above + height + extra_h).min(128);
        if (tx_row << MI_SIZE_LOG2) + height + extra_h >= tile.mi_row_end << MI_SIZE_LOG2 {
            ref_h = (above + (tile.mi_row_end << MI_SIZE_LOG2)).saturating_sub(tx_row << MI_SIZE_LOG2);
        }
        ref_w = ref_w.min(128);
        ref_h = ref_h.min(128);

        // The luma window, from (lx, ly) in luma.
        let mut luma = vec![0u16; REF_STRIDE * 130];
        let lx = (((base_c + col) << MI_SIZE_LOG2) as isize) - left as isize;
        let ly = (((base_r + row) << MI_SIZE_LOG2) as isize) - above as isize;
        let px = |i: isize, j: isize| self.luma(lx + i, ly + j);
        if above > 0 || left > 0 {
            match (sx, sy) {
                (1, 1) => {
                    for h in (0..ref_h).step_by(2) {
                        for w in (0..ref_w).step_by(2) {
                            if (h >= above && w >= left + width) || (h >= above + height && w >= left) {
                                continue;
                            }
                            let (mut t_off, mut c_off, mut b_off) = (0isize, 0isize, 0isize);
                            if above == LINES << sy && top_sb && h < above {
                                let l = (LINES << sy) as isize;
                                let hh = h as isize;
                                t_off = if h != 0 { l - hh } else { l - (hh + 1) };
                                c_off = l - (hh + 1);
                                b_off = l - (hh + 2);
                            }
                            let (h, w) = (h as isize, w as isize);
                            let (rc, rb) = (h + c_off, h + 1 + b_off);
                            let v = match filter {
                                1 => {
                                    px((w - 1).max(0), rc)?
                                        + 2 * px(w, rc)?
                                        + px(w + 1, rc)?
                                        + px((w - 1).max(0), rb)?
                                        + 2 * px(w, rb)?
                                        + px(w + 1, rb)?
                                }
                                2 => {
                                    let rt = if h != 0 { h - 1 } else { h } + t_off;
                                    px((w - 1).max(0), rc)? + 4 * px(w, rc)? + px(w + 1, rc)? + px(w, rt)? + px(w, rb)?
                                }
                                _ => (px(w, rc)? + px(w + 1, rc)? + px(w, rb)? + px(w + 1, rb)?) << 1,
                            };
                            *luma.at_mut((h as usize >> 1) * REF_STRIDE + (w as usize >> 1))? = v as u16;
                        }
                    }
                }
                (1, 0) => {
                    for h in 0..ref_h {
                        let c_off = if above == LINES && top_sb && h < above { (LINES - (h + 1)) as isize } else { 0 };
                        let r = h as isize + c_off;
                        for i in (0..ref_w as isize).step_by(2) {
                            let v = match filter {
                                1 => (px((i - 1).max(0), r)? + 2 * px(i, r)? + px(i + 1, r)?) << 1,
                                2 => px(i, r)? << 3,
                                _ => (px(i, r)? + px(i + 1, r)?) << 2,
                            };
                            *luma.at_mut(h * REF_STRIDE + (i as usize >> 1))? = v as u16;
                        }
                    }
                }
                (0, 0) => {
                    for h in 0..ref_h {
                        let c_off = if above == LINES && top_sb && h < above { (LINES - (h + 1)) as isize } else { 0 };
                        for i in 0..ref_w {
                            *luma.at_mut(h * REF_STRIDE + i)? = (px(i as isize, h as isize + c_off)? << 3) as u16;
                        }
                    }
                }
                _ => return Err(Error::Unsupported("4:4:0 chroma from luma")),
            }
        }
        above >>= sy;
        left >>= sx;
        ref_w >>= sx;
        ref_h >>= sy;

        // The chroma window: this plane's reconstruction above and left.
        let mut chroma = vec![0u16; REF_STRIDE * 130];
        if above > 0 || left > 0 {
            let p = self.frame.plane(plane)?;
            let (cx, cy) = (x0 as isize - left as isize, y0 as isize - above as isize);
            for h in 0..ref_h {
                for w in 0..ref_w {
                    if (h >= above && w >= left + tw) || (h >= above + th && w >= left) {
                        continue;
                    }
                    let mut h_off = 0;
                    if above == LINES {
                        if top_sb && h < above {
                            h_off = LINES - (h + 1);
                        } else if h == 0 {
                            h_off = 1;
                        }
                    }
                    let w_off = usize::from(left == LINES && w == 0);
                    let (x, y) = (cx + (w + w_off) as isize, cy + (h + h_off) as isize);
                    let v = match (usize::try_from(x), usize::try_from(y)) {
                        (Ok(x), Ok(y)) => p.get(x, y)?,
                        _ => return Err(Error::Invalid("MHCCP chroma sample outside the frame")),
                    };
                    *chroma.at_mut(h * REF_STRIDE + w)? = v;
                }
            }
        }

        // av2_mhccp_derive_multi_param_hv
        let dir = m.mh_dir;
        let mid = 1i32 << (bd - 1);
        let mut samples: Vec<([i32; N], i32)> = Vec::new();
        if above > 0 || left > 0 {
            for j in 1..ref_h.saturating_sub(1) {
                for i in 1..ref_w.saturating_sub(1) {
                    if i >= left && j >= above {
                        continue;
                    }
                    let off = if top_sb && above == LINES && j < above { above - 1 - j } else { 0 };
                    let r = j + off;
                    let l =
                        |rr: usize, cc: usize| -> Result<i32> { Ok(i32::from(*luma.at(rr * REF_STRIDE + cc)? >> 3)) };
                    let centre = l(r, i)?;
                    let first = match dir {
                        0 => centre,
                        1 => l(r - 1, i)?,
                        2 => l(r, i - 1)?,
                        _ => return Err(Error::Invalid("MHCCP direction")),
                    };
                    // A[] is int16_t in the C.
                    let a = [i32::from(first as i16), i32::from(non_linear(centre, mid, bd) as i16), mid];
                    samples.push((a, i32::from(*chroma.at(r * REF_STRIDE + i)?)));
                }
            }
        }
        let params = if samples.is_empty() {
            let mut p = [0i32; N];
            *p.at_mut(N - 1)? = 1 << MHCCP_DECIM_BITS;
            p
        } else {
            // The upper triangle of A^T A, and A^T y.
            let mut ata = [0i32; N * N];
            let mut ty = [0i32; N];
            for (a, y) in &samples {
                for c0 in 0..N {
                    let a0 = *a.at(c0)?;
                    for c1 in c0..N {
                        let v = ata.at_mut(c0 * N + c1)?;
                        *v = v.wrapping_add(a0.wrapping_mul(*a.at(c1)?));
                    }
                    let v = ty.at_mut(c0)?;
                    *v = v.wrapping_add(a0.wrapping_mul(*y));
                }
            }
            let count = samples.len() as u32;
            let ceil_log2 = if count < 2 { 0 } else { 32 - (count - 1).leading_zeros() as i32 };
            let shift = (MHCCP_DECIM_BITS as i32 + 6) - 2 * bd as i32 - ceil_log2;
            let scale = |v: i32| if shift >= 0 { v.wrapping_shl(shift as u32) } else { v >> -shift };
            for c0 in 0..N {
                for c1 in c0..N {
                    let v = ata.at_mut(c0 * N + c1)?;
                    *v = scale(*v);
                }
                let v = ty.at_mut(c0)?;
                *v = scale(*v);
            }
            gauss(&ata, &ty, bd)?
        };

        // mhccp_predict_hv_hbd, from the block's own luma in the window.
        let (have_top, have_left) = (above > 0, left > 0);
        let max = (1i32 << bd) - 1;
        for j in 0..th {
            for i in 0..tw {
                let at = |dj: isize, di: isize| -> Result<i32> {
                    let r = (above + j) as isize + dj;
                    let c = (left + i) as isize + di;
                    let k = usize::try_from(r).map_err(|_| Error::Invalid("MHCCP window"))? * REF_STRIDE
                        + usize::try_from(c).map_err(|_| Error::Invalid("MHCCP window"))?;
                    Ok(i32::from(*luma.at(k)?))
                };
                let centre = at(0, 0)?;
                let a = if j == 0 && !have_top { centre } else { at(-1, 0)? } >> 3;
                let c = if i == 0 && !have_left { centre } else { at(0, -1)? } >> 3;
                let v0 = match dir {
                    1 => a,
                    2 => c,
                    _ => centre >> 3,
                };
                // vector[] is uint16_t in the C.
                let vector = [v0, i32::from(non_linear(centre >> 3, mid, bd) as u16), mid];
                let mut sum = 0i32;
                for (p, v) in params.iter().zip(vector) {
                    sum = sum.wrapping_add(mul_fixed(*p, v, MHCCP_DECIM_BITS as i32));
                }
                let v = i32::from(sum.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16);
                *pred.at_mut(j * tw + i)? = v.clamp(0, max) as u16;
            }
        }
        Ok(())
    }
}
