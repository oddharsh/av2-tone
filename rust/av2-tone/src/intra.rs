//! Intra prediction: av2_predict_intra_block and what it calls in
//! reconintra.c and avm_dsp/intrapred.c. One transform block at a time, from
//! the reconstructed samples around it.
//!
//! Built: palette, DC (with IBP's blend), V, H, the three smooth modes,
//! Paeth, and every directional angle, including the edge filters, IBP's
//! second prediction, wide angles and multiple reference lines (MRL). Chroma
//! from luma starts from this file's DC prediction and finishes in cfl.rs.
//!
//! AVM keeps each edge in a buffer with 32 samples of room before index 0
//! (above-left and the samples past it); [`Edge`] does the same.

use crate::avm_defs::*;
use crate::blk::{At, t};
use crate::block::{Mi, Xd};
use crate::error::{Error, Result};
use crate::parse::FrameParse;
use crate::recon::{Event, Step};

const NEED_LEFT: u8 = 1 << 1;
const NEED_ABOVE: u8 = 1 << 2;
const NEED_ABOVERIGHT: u8 = 1 << 3;
const NEED_ABOVELEFT: u8 = 1 << 4;
const NEED_BOTTOMLEFT: u8 = 1 << 5;

/// extend_modes (static in reconintra.c, so gen/defs.ts can't reach it).
const EXTEND_MODES: [u8; 13] = [
    NEED_ABOVE | NEED_LEFT | NEED_ABOVELEFT,                                     // DC
    NEED_ABOVE,                                                                  // V
    NEED_LEFT,                                                                   // H
    NEED_ABOVE | NEED_ABOVERIGHT,                                                // D45
    NEED_LEFT | NEED_ABOVE | NEED_ABOVELEFT,                                     // D135
    NEED_LEFT | NEED_ABOVE | NEED_ABOVELEFT,                                     // D113
    NEED_LEFT | NEED_ABOVE | NEED_ABOVELEFT,                                     // D157
    NEED_LEFT | NEED_BOTTOMLEFT,                                                 // D203
    NEED_ABOVE | NEED_ABOVERIGHT,                                                // D67
    NEED_LEFT | NEED_ABOVE | NEED_ABOVELEFT | NEED_ABOVERIGHT | NEED_BOTTOMLEFT, // SMOOTH
    NEED_LEFT | NEED_ABOVE | NEED_BOTTOMLEFT,                                    // SMOOTH_V
    NEED_LEFT | NEED_ABOVE | NEED_ABOVERIGHT,                                    // SMOOTH_H
    NEED_LEFT | NEED_ABOVE | NEED_ABOVELEFT,                                     // PAETH
];

/// NUM_INTRA_NEIGHBOUR_PIXELS, and the 32 samples AVM keeps before index 0.
const EDGE_LEN: usize = (1 << MAX_TX_SIZE_LOG2) * 2 + 64;
const EDGE_ORIGIN: isize = 32;

/// One edge (above row or left column) of reference samples, indexed as AVM
/// indexes `above_row` and `left_col`: from -32 up.
#[derive(Clone)]
struct Edge([u16; EDGE_LEN]);

impl Edge {
    fn filled(v: u16) -> Edge {
        Edge([v; EDGE_LEN])
    }
    fn get(&self, i: isize) -> Result<u16> {
        let k = usize::try_from(i + EDGE_ORIGIN).map_err(|_| Error::Invalid("intra edge index"))?;
        Ok(*self.0.at(k)?)
    }
    fn set(&mut self, i: isize, v: u16) -> Result<()> {
        let k = usize::try_from(i + EDGE_ORIGIN).map_err(|_| Error::Invalid("intra edge index"))?;
        *self.0.at_mut(k)? = v;
        Ok(())
    }
    fn fill(&mut self, from: isize, n: usize, v: u16) -> Result<()> {
        for k in 0..n as isize {
            self.set(from + k, v)?;
        }
        Ok(())
    }
}

fn round2(v: i32, n: u32) -> i32 {
    if n == 0 { v } else { (v + (1 << (n - 1))) >> n }
}

fn clip(v: i32, bd: u32) -> u16 {
    v.clamp(0, (1 << bd) - 1) as u16
}

fn is_directional(mode: usize) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

/// resolve_divisor_32: a multiplier and shift that divide by `d`.
fn resolve_divisor(d: u32) -> Result<(i32, u32)> {
    let shift = 31 - d.leading_zeros();
    let e = d - (1 << shift);
    let f = if shift > DIV_LUT_BITS as u32 {
        (e + (1 << (shift - DIV_LUT_BITS as u32 - 1))) >> (shift - DIV_LUT_BITS as u32)
    } else {
        e << (DIV_LUT_BITS as u32 - shift)
    };
    Ok((i32::from(*DIV_LUT.at(f as usize)?), shift + DIV_LUT_PREC_BITS as u32))
}

/// av2_get_dx and av2_get_dy.
fn dx_dy(angle: i32) -> Result<(i32, i32)> {
    let d = |i: i32| -> Result<i32> { Ok(i32::from(*DR_INTRA_DERIVATIVE.at(i as usize)?)) };
    let dx = if angle > 0 && angle < 90 {
        d(angle)?
    } else if angle > 90 && angle < 180 {
        d(180 - angle)?
    } else {
        1
    };
    let dy = if angle > 90 && angle < 180 {
        d(angle - 90)?
    } else if angle > 180 && angle < 270 {
        d(270 - angle)?
    } else {
        1
    };
    Ok((dx, dy))
}

/// A predicted block, row by row, `w` wide.
struct Block {
    w: usize,
    h: usize,
    d: Vec<u16>,
}

impl Block {
    fn new(w: usize, h: usize) -> Block {
        Block { w, h, d: vec![0; w * h] }
    }
    fn get(&self, r: usize, c: usize) -> Result<u16> {
        Ok(*self.d.at(r * self.w + c)?)
    }
    fn set(&mut self, r: usize, c: usize, v: u16) -> Result<()> {
        let w = self.w;
        *self.d.at_mut(r * w + c)? = v;
        Ok(())
    }
    fn fill(&mut self, v: u16) {
        self.d.fill(v);
    }
}

// ---- the non-directional predictors (avm_dsp/intrapred.c) -----------------

fn pred_v(b: &mut Block, above: &Edge) -> Result<()> {
    for r in 0..b.h {
        for c in 0..b.w {
            b.set(r, c, above.get(c as isize)?)?;
        }
    }
    Ok(())
}

fn pred_h(b: &mut Block, left: &Edge) -> Result<()> {
    for r in 0..b.h {
        let v = left.get(r as isize)?;
        for c in 0..b.w {
            b.set(r, c, v)?;
        }
    }
    Ok(())
}

fn pred_paeth(b: &mut Block, above: &Edge, left: &Edge) -> Result<()> {
    let tl = i32::from(above.get(-1)?);
    for r in 0..b.h {
        let l = i32::from(left.get(r as isize)?);
        for c in 0..b.w {
            let t = i32::from(above.get(c as isize)?);
            let base = t + l - tl;
            let (pl, pt, ptl) = ((base - l).abs(), (base - t).abs(), (base - tl).abs());
            let v = if pl <= pt && pl <= ptl {
                l
            } else if pt <= ptl {
                t
            } else {
                tl
            };
            b.set(r, c, v as u16)?;
        }
    }
    Ok(())
}

/// highbd_smooth_predictor and its V and H halves. The C does its arithmetic
/// on int16_t-cast samples and keeps intermediates in uint16_t; the casts
/// here do the same.
fn pred_smooth(b: &mut Block, above: &Edge, left: &Edge, vert: bool, horz: bool) -> Result<()> {
    let (bw, bh) = (b.w, b.h);
    let lw = bw.trailing_zeros() as i32;
    let lh = bh.trailing_zeros() as i32;
    let bl = left.get(bh as isize)?;
    let tr = above.get(bw as isize)?;
    let scale = round2(lh - 2 + lw - 2, 2);
    const BLEND_MAX_LOG2: u32 = 5; // blk_size_log2[BLEND_WEIGHT_MAX]
    let divide_round = |v: i32, bits: u32| (v + (1 << (bits - 1))) >> bits;
    let weight = |i: usize| 32 >> 6.min(((i as i32) << 1) >> scale); // blk_size_log2[64] = 6
    for r in 0..bh {
        let s_top = weight(r);
        let l = left.get(r as isize)?;
        for c in 0..bw {
            let s_left = weight(c);
            let top = above.get(c as isize)?;
            let predv = bl
                .wrapping_add(
                    divide_round((top as i16 as i32 - bl as i16 as i32) * (bh - 1 - r) as i32, lh as u32) as u16
                );
            let predh = tr
                .wrapping_add(
                    divide_round((l as i16 as i32 - tr as i16 as i32) * (bw - 1 - c) as i32, lw as u32) as u16
                );
            let predv = predv
                .wrapping_add(
                    divide_round((top as i16 as i32 - predv as i16 as i32) * s_top, BLEND_MAX_LOG2 + 1) as u16
                );
            let predh =
                predh.wrapping_add(
                    divide_round((l as i16 as i32 - predh as i16 as i32) * s_left, BLEND_MAX_LOG2 + 1) as u16
                );
            let v = match (vert, horz) {
                (true, false) => predv,
                (false, true) => predh,
                _ => divide_round(i32::from(predv) + i32::from(predh), 1) as u16,
            };
            b.set(r, c, v)?;
        }
    }
    Ok(())
}

/// dc_pred_high[have_left][have_top]: DC from the edges present, or the
/// middle of the range with neither. Square blocks divide; rectangular ones
/// multiply by resolve_divisor_32's reciprocal (highbd_dc_predictor_rect).
fn pred_dc(b: &mut Block, above: &Edge, left: &Edge, have_left: bool, have_top: bool, bd: u32) -> Result<()> {
    let (bw, bh) = (b.w as i32, b.h as i32);
    let sum_above = || -> Result<i32> { (0..bw).map(|i| above.get(i as isize).map(i32::from)).sum() };
    let sum_left = || -> Result<i32> { (0..bh).map(|i| left.get(i as isize).map(i32::from)).sum() };
    let v = match (have_left, have_top) {
        (false, false) => 128 << (bd - 8),
        (false, true) => (sum_above()? + (bw >> 1)) / bw,
        (true, false) => (sum_left()? + (bh >> 1)) / bh,
        (true, true) => {
            let sum = sum_above()? + sum_left()?;
            if bw == bh {
                let count = bw + bh;
                (sum + (count >> 1)) / count
            } else {
                let (scale, shift) = resolve_divisor((bw + bh) as u32)?;
                let scale = i32::from(scale as u16);
                i32::from(clip((sum * scale + ((1 << shift) >> 1)) >> shift, bd))
            }
        }
    };
    b.fill(v as u16);
    Ok(())
}

/// highbd_dc_predictor_subsampled: DC for a CFL block wider or taller than
/// 32, from every other edge sample along the long side.
fn pred_dc_subsampled(
    b: &mut Block,
    above: &Edge,
    left: &Edge,
    have_top: bool,
    have_left: bool,
    bd: u32,
) -> Result<()> {
    let (bw, bh) = (b.w, b.h);
    let ss_hor = if bw > 32 { 2 } else { 1 };
    let ss_ver = if bh > 32 { 2 } else { 1 };
    let (mut sum, mut count) = (0i32, 0u32);
    if have_top {
        for i in (0..bw).step_by(ss_hor) {
            sum += i32::from(above.get(i as isize)?);
            count += 1;
        }
    }
    if have_left {
        for i in (0..bh).step_by(ss_ver) {
            sum += i32::from(left.get(i as isize)?);
            count += 1;
        }
    }
    let v = if count > 0 {
        let (scale, shift) = resolve_divisor(count)?;
        let scale = i32::from(scale as u16);
        i32::from(clip((sum * scale + ((1 << shift) >> 1)) >> shift, bd))
    } else {
        1 << (bd - 1)
    };
    b.fill(v as u16);
    Ok(())
}

/// ibp_dc_pred_high: IBP's blend of a DC block toward its edges, over the
/// first quarter of rows and columns.
fn pred_ibp_dc(b: &mut Block, above: &Edge, left: &Edge, have_left: bool, have_top: bool) -> Result<()> {
    let (bw, bh) = (b.w, b.h);
    let wref = IBP_WEIGHT_MAX as i32;
    let weights =
        |n: usize| -> Result<&'static [u8; 16]> { IBP_WEIGHTS.at(*SIZE_TO_WEIGHTS_INDEX.at(n >> 3)? as usize) };
    let blend = |edge: u16, d: u16, w: u8| -> u16 {
        round2(i32::from(edge) * (wref - i32::from(w)) + i32::from(d) * i32::from(w), IBP_WEIGHT_SHIFT as u32) as u16
    };
    match (have_left, have_top) {
        (true, false) => {
            let w = weights(bw)?;
            for r in 0..bh {
                let l = left.get(r as isize)?;
                for c in 0..bw >> 2 {
                    b.set(r, c, blend(l, b.get(r, c)?, *w.at(c)?))?;
                }
            }
        }
        (false, true) => {
            let w = weights(bh)?;
            for r in 0..bh >> 2 {
                for c in 0..bw {
                    b.set(r, c, blend(above.get(c as isize)?, b.get(r, c)?, *w.at(r)?))?;
                }
            }
        }
        (true, true) => {
            let (len_h, len_w) = (bh >> 2, bw >> 2);
            let (row_start, col_start) = if bw >= bh { (len_h, 0) } else { (0, len_w) };
            let w = weights(bh)?;
            for r in 0..len_h {
                for c in col_start..bw {
                    b.set(r, c, blend(above.get(c as isize)?, b.get(r, c)?, *w.at(r)?))?;
                }
            }
            let w = weights(bw)?;
            for r in row_start..bh {
                let l = left.get(r as isize)?;
                for c in 0..len_w {
                    b.set(r, c, blend(l, b.get(r, c)?, *w.at(c)?))?;
                }
            }
        }
        (false, false) => {}
    }
    Ok(())
}

// ---- the directional predictors (reconintra.c) -----------------------------

/// The 2-tap interpolation (chroma) or AVM's 4-tap IDIF filter (luma) at
/// `base` with a 1/32 `shift`.
fn interp(e: &Edge, base: isize, shift: usize, idif: bool, bd: u32) -> Result<u16> {
    if idif {
        let f = AV2_DR_INTERP_FILTER.at(shift)?;
        let mut v = 0i32;
        for (k, &tap) in f.iter().enumerate() {
            v += i32::from(tap) * i32::from(e.get(base - 1 + k as isize)?);
        }
        Ok(clip(round2(v, POWER_DR_INTERP_FILTER as u32), bd))
    } else {
        let v = i32::from(e.get(base)?) * (32 - shift as i32) + i32::from(e.get(base + 1)?) * shift as i32;
        Ok(round2(v, 5) as u16)
    }
}

/// av2_highbd_dr_prediction_z1 (and _idif): 0 < angle < 90, from above.
fn dr_z1(b: &mut Block, above: &Edge, dx: i32, mrl: usize, idif: bool, bd: u32) -> Result<()> {
    let (bw, bh) = (b.w, b.h);
    let max_base = (bw + bh) as isize - 1 + ((mrl as isize) << 1);
    let mut x = dx * (1 + mrl as i32);
    for r in 0..bh {
        let mut base = (x >> 6) as isize;
        let shift = ((x & 0x3f) >> 1) as usize;
        let past = if idif { base > max_base } else { base >= max_base };
        if past {
            let v = above.get(max_base)?;
            for rr in r..bh {
                for c in 0..bw {
                    b.set(rr, c, v)?;
                }
            }
            return Ok(());
        }
        for c in 0..bw {
            let inside = if idif { base <= max_base } else { base < max_base };
            let v = if inside { interp(above, base, shift, idif, bd)? } else { above.get(max_base)? };
            b.set(r, c, v)?;
            base += 1;
        }
        x += dx;
    }
    Ok(())
}

/// av2_highbd_dr_prediction_z2 (and _idif): 90 < angle < 180, from above
/// where the ray lands there and from the left otherwise.
fn dr_z2(
    b: &mut Block,
    above: &Edge,
    left: &Edge,
    (dx, dy): (i32, i32),
    mrl: usize,
    idif: bool,
    bd: u32,
) -> Result<()> {
    let min_base_x = -1 - mrl as i32;
    for r in 0..b.h {
        for c in 0..b.w {
            let y = r as i32 + 1;
            let x = ((c as i32) << 6) - (y + mrl as i32) * dx;
            let base_x = x >> 6;
            let v = if base_x >= min_base_x {
                interp(above, base_x as isize, ((x & 0x3f) >> 1) as usize, idif, bd)?
            } else {
                let x = c as i32 + 1;
                let y = ((r as i32) << 6) - (x + mrl as i32) * dy;
                interp(left, (y >> 6) as isize, ((y & 0x3f) >> 1) as usize, idif, bd)?
            };
            b.set(r, c, v)?;
        }
    }
    Ok(())
}

/// av2_highbd_dr_prediction_z3 (and _idif): 180 < angle < 270, from the left.
fn dr_z3(b: &mut Block, left: &Edge, dy: i32, mrl: usize, idif: bool, bd: u32) -> Result<()> {
    let (bw, bh) = (b.w, b.h);
    let max_base = (bw + bh) as isize - 1 + ((mrl as isize) << 1);
    let mut y = dy * (1 + mrl as i32);
    for c in 0..bw {
        let mut base = (y >> 6) as isize;
        let shift = ((y & 0x3f) >> 1) as usize;
        let mut r = 0;
        while r < bh {
            let inside = if idif { base <= max_base } else { base < max_base };
            if !inside {
                let v = left.get(max_base)?;
                for rr in r..bh {
                    b.set(rr, c, v)?;
                }
                break;
            }
            b.set(r, c, interp(left, base, shift, idif, bd)?)?;
            base += 1;
            r += 1;
        }
        y += dy;
    }
    Ok(())
}

/// highbd_dr_predictor (chroma) and highbd_dr_predictor_idif (luma). The
/// IDIF form first pads the edges its 4 taps read past.
fn dr_predict(
    b: &mut Block,
    above: &mut Edge,
    left: &mut Edge,
    angle: i32,
    mrl: usize,
    idif: bool,
    bd: u32,
) -> Result<()> {
    let (dx, dy) = dx_dy(angle)?;
    let (bw, bh) = (b.w as isize, b.h as isize);
    let max_base = bw + bh - 1 + ((mrl as isize) << 1);
    if angle > 0 && angle < 90 {
        if idif {
            let v = above.get(max_base)?;
            above.set(max_base + 1, v)?;
            above.set(max_base + 2, v)?;
        }
        dr_z1(b, above, dx, mrl, idif, bd)
    } else if angle > 90 && angle < 180 {
        if idif {
            let min_base = -(1 + mrl as isize);
            above.set(min_base - 1, above.get(min_base)?)?;
            left.set(min_base - 1, left.get(min_base)?)?;
            if mrl == 0 {
                above.set(bw, above.get(bw - 1)?)?;
                left.set(bh, left.get(bh - 1)?)?;
            }
        }
        dr_z2(b, above, left, (dx, dy), mrl, idif, bd)
    } else if angle > 180 && angle < 270 {
        if idif {
            let v = left.get(max_base)?;
            left.set(max_base + 1, v)?;
            left.set(max_base + 2, v)?;
        }
        dr_z3(b, left, dy, mrl, idif, bd)
    } else if angle == 90 {
        pred_v(b, above)
    } else if angle == 180 {
        pred_h(b, left)
    } else {
        Err(Error::Invalid("prediction angle"))
    }
}

/// highbd_second_dr_predictor (and _idif): IBP's prediction from the other
/// edge, as a z3 for angles under 90 and a z1 past 180.
fn second_dr(b: &mut Block, above: &mut Edge, left: &mut Edge, angle: i32, idif: bool, bd: u32) -> Result<()> {
    let max_base = (b.w + b.h) as isize - 1;
    if angle > 0 && angle < 90 {
        let dy = i32::from(*DR_INTRA_DERIVATIVE.at((90 - angle) as usize)?);
        if idif {
            let v = left.get(max_base)?;
            left.set(max_base + 1, v)?;
            left.set(max_base + 2, v)?;
        }
        dr_z3(b, left, dy, 0, idif, bd)
    } else {
        let dx = i32::from(*DR_INTRA_DERIVATIVE.at((angle - 180) as usize)?);
        if idif {
            let v = above.get(max_base)?;
            above.set(max_base + 1, v)?;
            above.set(max_base + 2, v)?;
        }
        dr_z1(b, above, dx, 0, idif, bd)
    }
}

/// av2_highbd_ibp_dr_prediction_z1 / _z3: the blend of the two directional
/// predictions, weighted by position (z3 reads the weights transposed).
fn ibp_blend(b: &mut Block, second: &Block, mode_index: usize, z3: bool) -> Result<()> {
    let col_shift = b.w >> (IBP_WEIGHT_SIZE_LOG2 + 1);
    let row_shift = b.h >> (IBP_WEIGHT_SIZE_LOG2 + 1);
    let max = IBP_WEIGHT_MAX as i32;
    for r in 0..b.h {
        for c in 0..b.w {
            let (ri, ci) = (r >> row_shift, c >> col_shift);
            let w = i32::from(if z3 {
                *IBP_DIRECTIONAL_WEIGHTS.at(ci)?.at(ri)?.at(mode_index)?
            } else {
                *IBP_DIRECTIONAL_WEIGHTS.at(ri)?.at(ci)?.at(mode_index)?
            });
            let v =
                round2(i32::from(b.get(r, c)?) * w + i32::from(second.get(r, c)?) * (max - w), IBP_WEIGHT_SHIFT as u32);
            b.set(r, c, v as u16)?;
        }
    }
    Ok(())
}

/// intra_edge_filter_strength.
fn edge_strength(bs0: usize, bs1: usize, delta: i32, smooth: bool) -> usize {
    let d = delta.abs();
    let wh = bs0 + bs1;
    let mut s = 0;
    if !smooth {
        if wh <= 8 {
            if d >= 56 {
                s = 1;
            }
        } else if wh <= 16 {
            if d >= 40 {
                s = 1;
            }
        } else if wh <= 24 {
            if d >= 8 {
                s = 1;
            }
            if d >= 16 {
                s = 2;
            }
            if d >= 32 {
                s = 3;
            }
        } else if wh <= 32 {
            if d >= 1 {
                s = 1;
            }
            if d >= 4 {
                s = 2;
            }
            if d >= 32 {
                s = 3;
            }
        } else if d >= 1 {
            s = 3;
        }
    } else if wh <= 8 {
        if d >= 40 {
            s = 1;
        }
        if d >= 64 {
            s = 2;
        }
    } else if wh <= 16 {
        if d >= 20 {
            s = 1;
        }
        if d >= 48 {
            s = 2;
        }
    } else if wh <= 24 {
        if d >= 4 {
            s = 3;
        }
    } else if d >= 1 {
        s = 3;
    }
    s
}

/// av2_filter_intra_edge_high: a 5-tap smoothing of `sz` samples from
/// `from`, leaving the first as it was.
fn filter_edge(e: &mut Edge, from: isize, sz: usize, strength: usize) -> Result<()> {
    if strength == 0 {
        return Ok(());
    }
    const KERNEL: [[i32; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
    let k = KERNEL.at(strength - 1)?;
    let mut edge = [0u16; 129];
    for (i, v) in edge.iter_mut().enumerate().take(sz) {
        *v = e.get(from + i as isize)?;
    }
    for i in 1..sz as isize {
        let mut s = 0i32;
        for (j, &tap) in k.iter().enumerate() {
            let p = (i - 2 + j as isize).clamp(0, sz as isize - 1);
            s += i32::from(*edge.at(p as usize)?) * tap;
        }
        e.set(from + i, ((s + 8) >> 4) as u16)?;
    }
    Ok(())
}

/// filter_intra_edge_corner_high.
fn filter_corner(above: &mut Edge, left: &mut Edge) -> Result<()> {
    let s = i32::from(left.get(0)?) * 5 + i32::from(above.get(-1)?) * 6 + i32::from(above.get(0)?) * 5;
    let v = ((s + 8) >> 4) as u16;
    above.set(-1, v)?;
    left.set(-1, v)
}

/// is_smooth, for the edge filter's choice of kernel.
fn is_smooth(m: &Mi, plane: usize) -> bool {
    if plane == 0 {
        matches!(m.mode, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
    } else {
        let tree = if m.tree_type == SHARED_PART { SHARED_PART } else { CHROMA_PART };
        !m.is_inter(tree) && matches!(m.uv_mode, UV_SMOOTH_PRED | UV_SMOOTH_V_PRED | UV_SMOOTH_H_PRED)
    }
}

/// What av2_predict_intra_block works out before building the edges.
struct Setup {
    mode: usize,
    p_angle: i32,
    angle_delta: i32,
    mrl: usize,
    multi_line: bool,
    apply_ibp: bool,
    edge_filter: bool,
    cfl_dc: bool,
    is_sb_boundary: bool,
    n_top: usize,
    n_topright: i32,
    n_left: usize,
    n_bottomleft: i32,
    /// get_filt_type's answer, and IBP's per-edge version.
    smooth_any: bool,
    smooth_above: bool,
    smooth_left: bool,
    bd: u32,
}

impl FrameParse<'_, '_> {
    fn sample(&self, plane: usize, x: isize, y: isize) -> Result<u16> {
        let (x, y) = (usize::try_from(x), usize::try_from(y));
        match (x, y) {
            (Ok(x), Ok(y)) => self.frame.plane(plane)?.get(x, y),
            _ => Err(Error::Invalid("reference sample outside the frame")),
        }
    }

    /// av2_predict_intra_block_facade for one transform block at (blk_row,
    /// blk_col) of the current block, in `plane`'s 4x4 units.
    pub(crate) fn predict_intra(
        &mut self,
        xd: &Xd,
        plane: usize,
        blk_row: usize,
        blk_col: usize,
        tx: usize,
    ) -> Result<()> {
        let m = self.grid.mi(xd.cur)?.clone();
        let (sx, sy) = self.ss(plane);
        let (txw, txh) = (t(&TX_SIZE_WIDE, tx)?, t(&TX_SIZE_HIGH, tx)?);
        let (r0, c0) =
            if plane > 0 { (m.chroma_ref.mi_row_base, m.chroma_ref.mi_col_base) } else { (xd.mi_row, xd.mi_col) };
        let x0 = (((c0 >> sx) + blk_col) << MI_SIZE_LOG2) as isize;
        let y0 = (((r0 >> sy) + blk_row) << MI_SIZE_LOG2) as isize;
        let event = |what: &'static str, built: bool| Event {
            step: Step::Intra,
            plane: plane as u8,
            x: x0 as u32,
            y: y0 as u32,
            w: txw as u32,
            h: txh as u32,
            what,
            built,
        };
        let mut b = Block::new(txw, txh);
        let mut what = self.predict_block(xd, &m, plane, blk_row, blk_col, tx, x0, y0, &mut b)?;
        if plane > 0 && m.uv_mode == UV_CFL_PRED && (self.enable_cfl || self.enable_mhccp) {
            what = match m.cfl_idx {
                0 => "cfl",
                CFL_MULTI_PARAM => "mhccp",
                _ => "cfl-derived",
            };
            // The DC prediction above, then the luma term on top of it.
            if !self.predict_cfl(xd, &m, plane, blk_row, blk_col, tx, x0 as usize, y0 as usize, &mut b.d)? {
                return self.emit(event(what, false));
            }
        }
        self.frame.plane_mut(plane)?.put_block(x0 as usize, y0 as usize, txw, txh, &b.d)?;
        self.emit(event(what, true))
    }

    /// av2_predict_intra_block: fills `b`, returns which predictor did.
    #[allow(clippy::too_many_arguments)]
    fn predict_block(
        &self,
        xd: &Xd,
        m: &Mi,
        plane: usize,
        row_off: usize,
        col_off: usize,
        tx: usize,
        x0: isize,
        y0: isize,
        b: &mut Block,
    ) -> Result<&'static str> {
        let (sx, sy) = self.ss(plane);
        let (txw, txh) = (t(&TX_SIZE_WIDE, tx)?, t(&TX_SIZE_HIGH, tx)?);
        let (x, y) = (col_off << MI_SIZE_LOG2, row_off << MI_SIZE_LOG2);
        let inter = m.is_inter(self.tree_type);
        let mode = if plane == 0 { m.mode } else { crate::residual::uv_to_y_mode(m.uv_mode)? };
        // pd->width and pd->height (set_plane_n4)
        let (wpx, hpx) = if plane > 0 {
            (
                (t(&BLOCK_SIZE_WIDE, m.chroma_ref.bsize_base)? >> sx).max(4),
                (t(&BLOCK_SIZE_HIGH, m.chroma_ref.bsize_base)? >> sy).max(4),
            )
        } else {
            (t(&BLOCK_SIZE_WIDE, m.sb_type[0])?, t(&BLOCK_SIZE_HIGH, m.sb_type[0])?)
        };

        if *m.palette_size.at(usize::from(plane > 0))? > 0 {
            if plane > 0 {
                return Err(Error::Unsupported("chroma palette"));
            }
            for r in 0..txh {
                for c in 0..txw {
                    let i = *self.palette_map.at((r + y) * wpx + c + x)? as usize;
                    b.set(r, c, *m.palette_colors.at(plane * PALETTE_MAX_SIZE + i)?)?;
                }
            }
            return Ok("palette");
        }

        let have_top = row_off > 0 || if plane > 0 { xd.chroma_up_available } else { xd.up_available };
        let have_left = col_off > 0 || if plane > 0 { xd.chroma_left_available } else { xd.left_available };
        let (mi_row, mi_col) =
            if plane > 0 { (m.chroma_ref.mi_row_base, m.chroma_ref.mi_col_base) } else { (xd.mi_row, xd.mi_col) };
        let init_bsize = *m.sb_type.at(usize::from(plane > 0))?;
        let bsize = if sx > 0 || sy > 0 { m.chroma_ref.bsize_base } else { init_bsize };
        let (mi_wide, mi_high) = (t(&MI_SIZE_WIDE, bsize)? as i64, t(&MI_SIZE_HIGH, bsize)? as i64);
        let lshift = |v: i64, s: usize| if v >= 0 { v << s } else { -((-v) << s) };
        let xr =
            lshift(self.tile.mi_col_end as i64 - mi_col as i64 - mi_wide, 2 - sx) + wpx as i64 - x as i64 - txw as i64;
        let yd =
            lshift(self.tile.mi_row_end as i64 - mi_row as i64 - mi_high, 2 - sy) + hpx as i64 - y as i64 - txh as i64;
        let (txw_u, txh_u) = (t(&TX_SIZE_WIDE_UNIT, tx)?, t(&TX_SIZE_HIGH_UNIT, tx)?);
        let right_available = mi_col + ((col_off + txw_u) << sx) < self.tile.mi_col_end;
        let bottom_available = yd > 0 && mi_row + ((row_off + txh_u) << sy) < self.tile.mi_row_end;

        let s = &self.h.seq;
        let apply_ibp = s.enable_ibp && tx != TX_4X4;
        let dr = is_directional(mode);
        let ext = *EXTEND_MODES.at(mode)?;
        let mut need_tr = ext & NEED_ABOVERIGHT != 0;
        let mut need_bl = ext & NEED_BOTTOMLEFT != 0;
        let mrl = if plane == 0 && !inter { m.mrl_index } else { 0 };
        let angle_delta = *m.angle_delta.at(usize::from(plane > 0))? * ANGLE_STEP as i32;
        let mut p_angle = 0;
        if dr {
            p_angle = i32::from(*MODE_TO_ANGLE_MAP.at(mode)?) + angle_delta + *[0, 1, -1, 0].at(mrl)?;
            if !inter {
                p_angle = wide_angle_angle(p_angle, txw as i32, txh as i32);
            }
            need_tr = if apply_ibp { !(90..=180).contains(&p_angle) } else { p_angle < 90 };
            need_bl = if apply_ibp { !(90..=180).contains(&p_angle) } else { p_angle > 180 };
        }
        let mut px_tr = 0;
        let have_tr = if need_tr {
            self.has_top_right(
                m,
                bsize,
                mi_row,
                mi_col,
                have_top,
                right_available,
                tx,
                plane,
                (sx, sy),
                row_off,
                col_off,
                xr,
                &mut px_tr,
                bsize != init_bsize,
            )? as i32
        } else {
            -1
        };
        let mut px_bl = 0;
        let have_bl = if need_bl {
            self.has_bottom_left(
                m,
                bsize,
                mi_row,
                mi_col,
                bottom_available,
                have_left,
                tx,
                plane,
                (sx, sy),
                row_off,
                col_off,
                yd,
                &mut px_bl,
                bsize != init_bsize,
            )? as i32
        } else {
            -1
        };
        let n_top = if have_top { (txw as i64).min(xr + txw as i64).max(0) as usize } else { 0 };
        let n_left = if have_left { (txh as i64).min(yd + txh as i64).max(0) as usize } else { 0 };
        let (above_m, left_m) = if plane == 0 { (xd.above, xd.left) } else { (xd.chroma_above, xd.chroma_left) };
        let smooth_of = |i: Option<usize>| -> Result<bool> {
            Ok(match i {
                Some(i) => is_smooth(self.grid.mi(i)?, plane),
                None => false,
            })
        };
        let (smooth_above, smooth_left) = (smooth_of(above_m)?, smooth_of(left_m)?);
        let mut st = Setup {
            mode,
            p_angle,
            angle_delta,
            mrl,
            multi_line: m.multi_line_mrl,
            apply_ibp,
            edge_filter: s.enable_intra_edge_filter,
            cfl_dc: plane > 0 && m.uv_mode == UV_CFL_PRED,
            is_sb_boundary: mi_row % self.mib_size == 0 && row_off == 0,
            n_top,
            n_topright: 0,
            n_left,
            n_bottomleft: 0,
            smooth_any: smooth_above || smooth_left,
            smooth_above,
            smooth_left,
            bd: s.bit_depth,
        };
        if mrl != 0 {
            st.n_topright = if have_tr != 0 { px_tr as i32 } else { 0 };
            st.n_bottomleft = if have_bl != 0 { px_bl as i32 } else { 0 };
            self.build_mrl(&st, plane, x0, y0, tx, b)?;
            return Ok("mrl");
        }
        st.n_topright = if have_tr > 0 { px_tr as i32 } else { have_tr };
        st.n_bottomleft = if have_bl > 0 { px_bl as i32 } else { have_bl };
        self.build_default(&st, plane, x0, y0, b)
    }

    /// av2_build_intra_predictors_high_default: edges from the row above and
    /// the column to the left, then the predictor.
    #[allow(clippy::too_many_arguments)]
    fn build_default(&self, st: &Setup, plane: usize, x0: isize, y0: isize, b: &mut Block) -> Result<&'static str> {
        let (txw, txh) = (b.w, b.h);
        let bd = st.bd;
        let base = 128u16 << (bd - 8);
        let mode = st.mode;
        let dr = is_directional(mode);
        let ext = *EXTEND_MODES.at(mode)?;
        let (mut need_left, mut need_above, mut need_al) =
            (ext & NEED_LEFT != 0, ext & NEED_ABOVE != 0, ext & NEED_ABOVELEFT != 0);
        let p = st.p_angle;
        if dr {
            (need_above, need_left, need_al) = if p < 90 {
                (true, false, true)
            } else if p == 90 {
                (true, false, false)
            } else if p < 180 {
                (true, true, true)
            } else if p == 180 {
                (false, true, false)
            } else {
                (false, true, true)
            };
            if st.apply_ibp {
                (need_above, need_left, need_al) = (true, true, true);
            }
        }
        let above_ref = |i: isize| self.sample(plane, x0 + i, y0 - 1);
        let left_ref = |i: isize| self.sample(plane, x0 - 1, y0 + i);
        let (n_top, n_left) = (st.n_top, st.n_left);

        if !st.multi_line && ((!need_above && n_left == 0) || (!need_left && n_top == 0)) {
            let v = if need_left {
                if n_top > 0 { above_ref(0)? } else { base + 1 }
            } else if n_left > 0 {
                left_ref(0)?
            } else {
                base - 1
            };
            b.fill(v);
            return Ok(label(mode));
        }

        // AVM leaves these buffers uninitialized and fills what it reads.
        let mut left = Edge::filled(0);
        let mut above = Edge::filled(0);
        if need_left {
            let needed = txh + if st.n_bottomleft >= 0 { txw } else { 3 };
            let mut i = 0;
            if n_left > 0 {
                while i < n_left {
                    left.set(i as isize, left_ref(i as isize)?)?;
                    i += 1;
                }
                if st.n_bottomleft > 0 {
                    while i < txh + st.n_bottomleft as usize {
                        left.set(i as isize, left_ref(i as isize)?)?;
                        i += 1;
                    }
                }
                if i < needed {
                    let v = left.get(i as isize - 1)?;
                    left.fill(i as isize, needed - i, v)?;
                }
            } else if n_top > 0 {
                left.fill(0, needed, above_ref(0)?)?;
            } else {
                left.fill(0, needed, base + 1)?;
            }
        }
        if need_above {
            let needed = txw + if st.n_topright >= 0 { txh } else { 0 };
            if n_top > 0 {
                for i in 0..n_top {
                    above.set(i as isize, above_ref(i as isize)?)?;
                }
                let mut i = n_top;
                if st.n_topright > 0 {
                    for k in 0..st.n_topright as usize {
                        above.set((txw + k) as isize, above_ref((txw + k) as isize)?)?;
                    }
                    i += st.n_topright as usize;
                }
                if i < needed {
                    let v = above.get(i as isize - 1)?;
                    above.fill(i as isize, needed - i, v)?;
                }
            } else if n_left > 0 {
                above.fill(0, needed, left_ref(0)?)?;
            } else {
                above.fill(0, needed, base - 1)?;
            }
        }
        if need_al {
            let v = if n_top > 0 && n_left > 0 {
                above.set(-1, self.sample(plane, x0 - 1, y0 - 1)?)?;
                left.set(-1, self.sample(plane, x0 - 1, y0 - 1)?)?;
                None
            } else if n_top > 0 {
                Some(above_ref(0)?)
            } else if n_left > 0 {
                Some(left_ref(0)?)
            } else {
                Some(base)
            };
            if let Some(v) = v {
                above.set(-1, v)?;
                left.set(-1, v)?;
            }
        }

        if dr {
            if st.edge_filter {
                self.filter_edges(st, &mut above, &mut left, need_above, need_left, need_al, txw, txh)?;
            }
            let idif = plane == 0;
            dr_predict(b, &mut above, &mut left, p, 0, idif, bd)?;
            if st.apply_ibp && st.angle_delta % 2 == 0 && plane == 0 {
                self.ibp_directional(st, b, &mut above, &mut left, idif)?;
            }
            return Ok("directional");
        }
        if mode == DC_PRED {
            if st.cfl_dc && (txw > 32 || txh > 32) {
                pred_dc_subsampled(b, &above, &left, n_top > 0, n_left > 0, bd)?;
            } else {
                pred_dc(b, &above, &left, n_left > 0, n_top > 0, bd)?;
            }
            if st.apply_ibp && !st.cfl_dc && (n_left > 0 || n_top > 0) {
                pred_ibp_dc(b, &above, &left, n_left > 0, n_top > 0)?;
            }
            return Ok("dc");
        }
        predict_nondirectional(b, mode, &above, &left)?;
        Ok(label(mode))
    }

    /// The edge filters both builders run on a directional block.
    #[allow(clippy::too_many_arguments)]
    fn filter_edges(
        &self,
        st: &Setup,
        above: &mut Edge,
        left: &mut Edge,
        need_above: bool,
        need_left: bool,
        need_al: bool,
        txw: usize,
        txh: usize,
    ) -> Result<()> {
        let p = st.p_angle;
        let mut need_right = p < 90;
        let mut need_bottom = p > 180;
        let (mut ft_above, mut ft_left) = (st.smooth_any, st.smooth_any);
        let (mut angle_above, mut angle_left) = (p - 90, p - 180);
        if st.apply_ibp {
            need_right |= p > 180;
            need_bottom |= p < 90;
            ft_above = st.smooth_above;
            ft_left = st.smooth_left;
            if p > 180 {
                angle_above = p - 180 - 90;
            }
            if p < 90 {
                angle_left = p;
            }
        }
        if p == 90 || p == 180 {
            return Ok(());
        }
        let ab_le = usize::from(need_al);
        if need_above && need_left && txw + txh >= 24 {
            filter_corner(above, left)?;
        }
        if need_above && st.n_top > 0 {
            let strength = edge_strength(txw, txh, angle_above, ft_above);
            let n = st.n_top + ab_le + if need_right { txh } else { 0 };
            filter_edge(above, -(ab_le as isize), n, strength)?;
        }
        if need_left && st.n_left > 0 {
            let strength = edge_strength(txh, txw, angle_left, ft_left);
            let n = st.n_left + ab_le + if need_bottom { txw } else { 0 };
            filter_edge(left, -(ab_le as isize), n, strength)?;
        }
        Ok(())
    }

    /// IBP's second directional prediction and its blend, for angles under
    /// 90 or past 180 whose mode index has IBP on.
    fn ibp_directional(&self, st: &Setup, b: &mut Block, above: &mut Edge, left: &mut Edge, idif: bool) -> Result<()> {
        let p = st.p_angle;
        let (index, z3) = if p > 0 && p < 90 {
            (*ANGLE_TO_MODE_INDEX.at(p as usize)? as usize, false)
        } else if p > 180 && p < 270 {
            (*ANGLE_TO_MODE_INDEX.at((270 - p) as usize)? as usize, true)
        } else {
            return Ok(());
        };
        if *IS_IBP_ENABLED.at(index)? == 0 {
            return Ok(());
        }
        let mut second = Block::new(b.w, b.h);
        second_dr(&mut second, above, left, p, idif, st.bd)?;
        ibp_blend(b, &second, index, z3)
    }

    /// av2_build_intra_predictors_high: the multiple-reference-line builder,
    /// which reads its edges `mrl` lines out (the above row from the nearest
    /// line at a superblock's top), never filters them, and with
    /// multi_line_mrl averages in a prediction from the nearest line.
    #[allow(clippy::too_many_arguments)]
    fn build_mrl(&self, st: &Setup, plane: usize, x0: isize, y0: isize, tx: usize, b: &mut Block) -> Result<()> {
        let (txw, txh) = (b.w, b.h);
        let bd = st.bd;
        let base = 128u16 << (bd - 8);
        let mode = st.mode;
        let mrl = st.mrl;
        let dr = is_directional(mode);
        let ext = *EXTEND_MODES.at(mode)?;
        let (mut need_left, mut need_above, mut need_al) =
            (ext & NEED_LEFT != 0, ext & NEED_ABOVE != 0, ext & NEED_ABOVELEFT != 0);
        let above_mrl = if st.is_sb_boundary { 0 } else { mrl as isize };
        let (ay1, lx1) = (y0 - 1 - above_mrl, x0 - 1 - mrl as isize);
        let above1 = |i: isize| self.sample(plane, x0 + i, ay1);
        let left1 = |i: isize| self.sample(plane, lx1, y0 + i);
        let above2 = |i: isize| self.sample(plane, x0 + i, y0 - 1);
        let left2 = |i: isize| self.sample(plane, x0 - 1, y0 + i);
        let mut l1 = Edge::filled(base + 1);
        let mut a1 = Edge::filled(base - 1);
        let mut l2 = Edge::filled(base + 1);
        let mut a2 = Edge::filled(base - 1);
        let apply_ibp = self.h.seq.enable_ibp && tx != TX_4X4;
        let p = st.p_angle;
        if dr {
            (need_above, need_left, need_al) = if p < 90 {
                (true, false, true)
            } else if p == 90 {
                (true, false, false)
            } else if p < 180 {
                (true, true, true)
            } else if p == 180 {
                (false, true, false)
            } else {
                (false, true, true)
            };
            if apply_ibp {
                (need_above, need_left, need_al) = (true, true, true);
            }
        }
        let (n_top, n_left) = (st.n_top, st.n_left);
        if !st.multi_line && ((!need_above && n_left == 0) || (!need_left && n_top == 0)) {
            let v = if need_left {
                if n_top > 0 { above1(0)? } else { base + 1 }
            } else if n_left > 0 {
                left1(0)?
            } else {
                base - 1
            };
            b.fill(v);
            return Ok(());
        }
        if need_left {
            let mut need_bottom = ext & NEED_BOTTOMLEFT != 0;
            if dr {
                need_bottom = if apply_ibp { !(90..=180).contains(&p) } else { p > 180 };
            }
            let needed = txh + if need_bottom { txw } else { 3 } + (mrl << 1);
            let mut i = 0;
            if n_left > 0 {
                while i < n_left {
                    l1.set(i as isize, left1(i as isize)?)?;
                    l2.set(i as isize, left2(i as isize)?)?;
                    i += 1;
                }
                if need_bottom && st.n_bottomleft > 0 {
                    while i < txh + st.n_bottomleft as usize {
                        l1.set(i as isize, left1(i as isize)?)?;
                        l2.set(i as isize, left2(i as isize)?)?;
                        i += 1;
                    }
                }
                if i < needed {
                    let (v1, v2) = (l1.get(i as isize - 1)?, l2.get(i as isize - 1)?);
                    l1.fill(i as isize, needed - i, v1)?;
                    l2.fill(i as isize, needed - i, v2)?;
                }
            } else if n_top > 0 {
                l1.fill(0, needed, above1(0)?)?;
                l2.fill(0, needed, above2(0)?)?;
            }
        }
        if need_above {
            let mut need_right = ext & NEED_ABOVERIGHT != 0;
            if dr {
                need_right = if apply_ibp { !(90..=180).contains(&p) } else { p < 90 };
            }
            let needed = txw + if need_right { txh } else { 0 } + (mrl << 1);
            if n_top > 0 {
                for i in 0..n_top as isize {
                    a1.set(i, above1(i)?)?;
                    a2.set(i, above2(i)?)?;
                }
                let mut i = n_top;
                if need_right && st.n_topright > 0 {
                    for k in 0..st.n_topright as isize {
                        let at = txw as isize + k;
                        a1.set(at, above1(at)?)?;
                        a2.set(at, above2(at)?)?;
                    }
                    i += st.n_topright as usize;
                }
                if i < needed {
                    let (v1, v2) = (a1.get(i as isize - 1)?, a2.get(i as isize - 1)?);
                    a1.fill(i as isize, needed - i, v1)?;
                    a2.fill(i as isize, needed - i, v2)?;
                }
            } else if n_left > 0 {
                a1.fill(0, needed, left1(0)?)?;
                a2.fill(0, needed, left2(0)?)?;
            }
        }
        if need_al {
            for i in 1..=(mrl as isize + 1) {
                if n_top > 0 && n_left > 0 {
                    a1.set(-i, above1(-i)?)?;
                    a2.set(-i, above2(-i)?)?;
                    if st.is_sb_boundary {
                        l1.set(-i, self.sample(plane, lx1, y0 - 1)?)?;
                        l2.set(-i, self.sample(plane, x0 - 1, y0 - 1)?)?;
                    } else {
                        l1.set(-i, self.sample(plane, lx1, y0 - i)?)?;
                        l2.set(-i, self.sample(plane, x0 - 1, y0 - i)?)?;
                    }
                } else {
                    let (v1, v2) = if n_top > 0 {
                        (above1(0)?, above2(0)?)
                    } else if n_left > 0 {
                        (left1(0)?, left2(0)?)
                    } else {
                        (base, base)
                    };
                    a1.set(-i, v1)?;
                    l1.set(-i, v1)?;
                    a2.set(-i, v2)?;
                    l2.set(-i, v2)?;
                }
            }
        }
        if dr {
            // The edge filter and IBP need mrl_index 0, which this builder
            // never has.
            let idif = plane == 0;
            dr_predict(b, &mut a1, &mut l1, p, mrl, idif, bd)?;
            if st.multi_line && tx != TX_4X4 {
                let mut line0 = Block::new(txw, txh);
                dr_predict(&mut line0, &mut a2, &mut l2, p, 0, idif, bd)?;
                for (d, s) in b.d.iter_mut().zip(&line0.d) {
                    *d = (u32::from(*d) + u32::from(*s)).div_ceil(2) as u16;
                }
            }
            return Ok(());
        }
        if mode == DC_PRED {
            if st.cfl_dc && (txw > 32 || txh > 32) {
                pred_dc_subsampled(b, &a1, &l1, n_top > 0, n_left > 0, bd)?;
            } else {
                pred_dc(b, &a1, &l1, n_left > 0, n_top > 0, bd)?;
            }
            if apply_ibp && !st.cfl_dc && (n_left > 0 || n_top > 0) {
                pred_ibp_dc(b, &a1, &l1, n_left > 0, n_top > 0)?;
            }
            return Ok(());
        }
        predict_nondirectional(b, mode, &a1, &l1)
    }

    /// has_top_right: whether the samples above and right of the transform
    /// block are decoded, and how many of them (`px`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn has_top_right(
        &self,
        m: &Mi,
        bsize: usize,
        mi_row: usize,
        mi_col: usize,
        top_available: bool,
        right_available: bool,
        tx: usize,
        plane: usize,
        (sx, sy): (usize, usize),
        row_off: usize,
        col_off: usize,
        px_to_right: i64,
        px: &mut usize,
        altered: bool,
    ) -> Result<bool> {
        if !top_available || !right_available {
            return Ok(false);
        }
        let bw_unit = t(&MI_SIZE_WIDE, bsize)?;
        let plane_bw_unit = (bw_unit >> sx).max(1);
        let tr_count = t(&TX_SIZE_WIDE_UNIT, tx)?;
        let common = (t(&TX_SIZE_WIDE, tx)? as i64).min(px_to_right);
        if common <= 0 {
            return Ok(false);
        }
        if plane > 0 && t(&TX_SIZE_WIDE, tx)? > 32 {
            return Ok(false);
        }
        *px = common as usize;
        // TX_PARTITION_HORZ5 and VERT5 never reach here: the parse refuses
        // transform partitions.
        if row_off > 0 {
            let bw64 = t(&MI_SIZE_WIDE, BLOCK_64X64)? >> sx;
            if t(&BLOCK_SIZE_WIDE, bsize)? > t(&BLOCK_SIZE_WIDE, BLOCK_64X64)? {
                let tr_col = col_off + tr_count;
                let bh64 = t(&MI_SIZE_HIGH, BLOCK_64X64)? >> sy;
                if tr_col != plane_bw_unit && tr_col % bw64 == 0 && row_off % bh64 == 0 {
                    let bw128 = t(&MI_SIZE_WIDE, BLOCK_128X128)? >> sx;
                    let bh128 = t(&MI_SIZE_HIGH, BLOCK_128X128)? >> sy;
                    return Ok(!(row_off % bh128 != 0 && tr_col % bw128 == 0));
                }
                return Ok(col_off % bw64 + tr_count < bw64);
            }
            return Ok(col_off + tr_count < plane_bw_unit);
        }
        if col_off + tr_count < plane_bw_unit {
            return Ok(true);
        }
        let sb = t(&MI_SIZE_WIDE, self.sb_size)?;
        let (row_al, col_al) =
            if altered { (m.chroma_ref.mi_row_base, m.chroma_ref.mi_col_base) } else { (mi_row, mi_col) };
        let tr_row = (row_al & (sb - 1)) as isize - 1;
        let tr_col = (col_al & (sb - 1)) + t(&MI_SIZE_WIDE, bsize)?;
        if tr_row < 0 {
            return Ok(true);
        }
        if tr_col >= sb {
            return Ok(false);
        }
        let map = self.mi_coded.at(usize::from(self.tree_type == CHROMA_PART))?;
        let off = tr_row as usize * self.mib_size + tr_col;
        let has = *map.at(off)? == 1;
        if has {
            let mut n = 0;
            for i in 0..tr_count << sx {
                if tr_col + i >= sb || *map.at(off + i)? != 1 {
                    break;
                }
                n += 1;
            }
            *px = ((n << MI_SIZE_LOG2) >> sx).min(common as usize);
        }
        Ok(has)
    }

    /// has_bottom_left: the same below and left.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn has_bottom_left(
        &self,
        m: &Mi,
        bsize: usize,
        mi_row: usize,
        mi_col: usize,
        bottom_available: bool,
        left_available: bool,
        tx: usize,
        plane: usize,
        (sx, sy): (usize, usize),
        row_off: usize,
        col_off: usize,
        px_to_bottom: i64,
        px: &mut usize,
        altered: bool,
    ) -> Result<bool> {
        if !bottom_available || !left_available {
            return Ok(false);
        }
        let common = (t(&TX_SIZE_HIGH, tx)? as i64).min(px_to_bottom);
        if common <= 0 {
            return Ok(false);
        }
        if plane > 0 && t(&TX_SIZE_HIGH, tx)? > 32 {
            return Ok(false);
        }
        *px = common as usize;
        let txh_u = t(&TX_SIZE_HIGH_UNIT, tx)?;
        if t(&BLOCK_SIZE_WIDE, bsize)? > t(&BLOCK_SIZE_WIDE, BLOCK_64X64)? && col_off > 0 {
            let bw64 = t(&MI_SIZE_WIDE, BLOCK_64X64)? >> sx;
            if col_off % bw64 == 0 {
                let bh64 = t(&MI_SIZE_HIGH, BLOCK_64X64)? >> sy;
                let row_off_64 = row_off % bh64;
                let plane_bh_unit = (t(&MI_SIZE_HIGH, bsize)? >> sy).min(bh64);
                let bw128 = t(&MI_SIZE_WIDE, BLOCK_128X128)? >> sx;
                if col_off % bw128 == 0 {
                    let bh128 = t(&MI_SIZE_HIGH, BLOCK_128X128)? >> sy;
                    return Ok(row_off % bh128 + txh_u < bh128);
                }
                return Ok(row_off_64 + txh_u < plane_bh_unit);
            }
        }
        if col_off > 0 {
            return Ok(false);
        }
        let plane_bh_unit = (t(&MI_SIZE_HIGH, bsize)? >> sy).max(1);
        if row_off + txh_u < plane_bh_unit {
            return Ok(true);
        }
        let sb = t(&MI_SIZE_HIGH, self.sb_size)?;
        let (row_al, col_al) =
            if altered { (m.chroma_ref.mi_row_base, m.chroma_ref.mi_col_base) } else { (mi_row, mi_col) };
        let bl_row = (row_al & (sb - 1)) + t(&MI_SIZE_HIGH, bsize)?;
        let bl_col = (col_al & (sb - 1)) as isize - 1;
        if bl_col < 0 {
            let sb_h = t(&BLOCK_SIZE_HIGH, self.sb_size)? >> sy;
            let bottom = (((row_al & (sb - 1)) << MI_SIZE_LOG2) + t(&BLOCK_SIZE_HIGH, bsize)?) >> sy;
            let n = (sb_h as i64 - bottom as i64).min(common);
            *px = n.max(0) as usize;
            return Ok(n > 0);
        }
        if bl_row >= sb {
            return Ok(false);
        }
        let map = self.mi_coded.at(usize::from(self.tree_type == CHROMA_PART))?;
        let off = bl_row * self.mib_size + bl_col as usize;
        let has = *map.at(off)? == 1;
        if has {
            let mut n = 0;
            for i in 0..txh_u << sy {
                if bl_row + i >= sb || *map.at(off + i * self.mib_size)? != 1 {
                    break;
                }
                n += 1;
            }
            *px = ((n << MI_SIZE_LOG2) >> sy).min(common as usize);
        }
        Ok(has)
    }
}

/// wide_angle_mapping's angle: a directional prediction on a thin transform
/// turns 180 degrees across it.
fn wide_angle_angle(p: i32, w: i32, h: i32) -> i32 {
    let th = [
        (2, WAIP_WH_RATIO_2_THRES as i32),
        (4, WAIP_WH_RATIO_4_THRES as i32),
        (8, WAIP_WH_RATIO_8_THRES as i32),
        (16, WAIP_WH_RATIO_16_THRES as i32),
    ];
    if th.iter().any(|&(k, th)| h == k * w && p < th) {
        p + 180
    } else if th.iter().any(|&(k, th)| w == k * h && p > 270 - th) {
        p - 180
    } else {
        p
    }
}

/// pred_high[mode]: V, H, Paeth and the smooth modes.
fn predict_nondirectional(b: &mut Block, mode: usize, above: &Edge, left: &Edge) -> Result<()> {
    match mode {
        V_PRED => pred_v(b, above),
        H_PRED => pred_h(b, left),
        PAETH_PRED => pred_paeth(b, above, left),
        SMOOTH_PRED => pred_smooth(b, above, left, true, true),
        SMOOTH_V_PRED => pred_smooth(b, above, left, true, false),
        SMOOTH_H_PRED => pred_smooth(b, above, left, false, true),
        _ => Err(Error::Invalid("intra mode")),
    }
}

fn label(mode: usize) -> &'static str {
    match mode {
        DC_PRED => "dc",
        V_PRED => "v",
        H_PRED => "h",
        SMOOTH_PRED => "smooth",
        SMOOTH_V_PRED => "smooth_v",
        SMOOTH_H_PRED => "smooth_h",
        PAETH_PRED => "paeth",
        _ => "directional",
    }
}
