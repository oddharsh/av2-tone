//! The constrained directional enhancement filter: av2_cdef_frame (cdef.c)
//! and its kernels (cdef_block.c), the second of AV2's loop filters.
//!
//! The frame is cut into 64x64 filter blocks, each with a strength index the
//! parse read into its first block's mode info. Every 8x8 of a filter block
//! that isn't skipped gets a direction from its luma (the line whose
//! averages fit the samples best) and a primary strength scaled by how
//! strongly directional it is. Each sample then moves toward its neighbours
//! along that direction (primary taps) and across it (secondary taps), each
//! difference squeezed by `constrain` so that edges survive.
//!
//! AVM filters each block in place but reads only unfiltered samples: the
//! rows above and below come from line buffers saved before their filter
//! block row ran, and the columns to the left from a buffer saved before the
//! block on the left was filtered. Outside the frame (in mi units) it reads
//! CDEF_VERY_LARGE, which the taps ignore. So this port filters from a copy
//! of the deblocked frame with that border, which is what AVM's buffers add
//! up to.
//!
//! Not here, because a key frame in scope never reaches them: lossless
//! blocks (refused by the parse, and refused below), and filtering stopped
//! at tile edges (refused below).

use crate::avm_defs::*;
use crate::blk::At;
use crate::error::{Error, Result};
use crate::parse::FrameParse;
use crate::recon::{Event, Plane, Step};

/// A 64x64 filter block, in 8x8 units.
const FB: usize = 8;

/// The deblocked plane CDEF reads, with CDEF_VERY_LARGE outside the frame.
struct Source<'a> {
    plane: &'a Plane,
    /// The frame's size in this plane: mi_cols and mi_rows, in samples.
    width: isize,
    height: isize,
}

impl Source<'_> {
    fn get(&self, x: isize, y: isize) -> Result<i32> {
        if x < 0 || y < 0 || x >= self.width || y >= self.height {
            return Ok(CDEF_VERY_LARGE as i32);
        }
        Ok(i32::from(self.plane.get(x as usize, y as usize)?))
    }
}

/// av2_cdef_directions[dir][k] as (dy, dx). AVM's table holds offsets into a
/// buffer CDEF_BSTRIDE wide; every tap is within 2 columns, which pins down
/// the row.
fn direction(dir: isize, k: usize) -> Result<(isize, isize)> {
    let off = isize::from(*CDEF_DIRECTIONS_PADDED.at((dir + 2) as usize)?.at(k)?);
    let s = CDEF_BSTRIDE as isize;
    let dy = (off + 2).div_euclid(s);
    Ok((dy, off - dy * s))
}

/// get_msb.
fn msb(v: i32) -> i32 {
    31 - v.leading_zeros() as i32
}

/// constrain: the part of a neighbour's difference the filter keeps.
fn constrain(diff: i32, threshold: i32, damping: i32) -> i32 {
    if threshold == 0 {
        return 0;
    }
    let shift = (damping - msb(threshold)).max(0);
    let kept = diff.abs().min((threshold - (diff.abs() >> shift)).max(0));
    if diff < 0 { -kept } else { kept }
}

/// adjust_strength: the luma primary strength, scaled by the 8x8's
/// directional variance.
fn adjust_strength(strength: i32, var: i32) -> i32 {
    let i = if var >> 6 != 0 { msb(var >> 6).min(12) } else { 0 };
    if var != 0 { (strength * (4 + i) + 8) >> 4 } else { 0 }
}

/// av2_cdef_find_dir_c: the direction of the 8x8 at (x, y), and the
/// variance it carries over the orthogonal one.
fn find_dir(src: &Source, x: isize, y: isize, coeff_shift: u32) -> Result<(isize, i32)> {
    const DIV: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];
    let mut partial = [[0i32; 15]; 8];
    for i in 0..8usize {
        for j in 0..8usize {
            let v = (src.get(x + j as isize, y + i as isize)? >> coeff_shift) - 128;
            for (d, k) in
                [i + j, i + j / 2, i, 3 + i - j / 2, 7 + i - j, 3 - i / 2 + j, j, i / 2 + j].into_iter().enumerate()
            {
                *partial.at_mut(d)?.at_mut(k)? += v;
            }
        }
    }
    let p = |d: usize, k: usize| -> Result<i32> { Ok(*partial.at(d)?.at(k)?) };
    let mut cost = [0i32; 8];
    for i in 0..8 {
        cost[2] += p(2, i)? * p(2, i)?;
        cost[6] += p(6, i)? * p(6, i)?;
    }
    cost[2] *= DIV[8];
    cost[6] *= DIV[8];
    for i in 0..7 {
        let w = *DIV.at(i + 1)?;
        cost[0] += (p(0, i)? * p(0, i)? + p(0, 14 - i)? * p(0, 14 - i)?) * w;
        cost[4] += (p(4, i)? * p(4, i)? + p(4, 14 - i)? * p(4, 14 - i)?) * w;
    }
    cost[0] += p(0, 7)? * p(0, 7)? * DIV[8];
    cost[4] += p(4, 7)? * p(4, 7)? * DIV[8];
    for d in [1usize, 3, 5, 7] {
        let mut c = 0;
        for j in 0..5 {
            c += p(d, 3 + j)? * p(d, 3 + j)?;
        }
        c *= DIV[8];
        for j in 0..3 {
            c += (p(d, j)? * p(d, j)? + p(d, 10 - j)? * p(d, 10 - j)?) * *DIV.at(2 * j + 2)?;
        }
        *cost.at_mut(d)? = c;
    }
    let (mut best_dir, mut best_cost) = (0usize, 0i32);
    for (d, &c) in cost.iter().enumerate() {
        if c > best_cost {
            best_cost = c;
            best_dir = d;
        }
    }
    let var = (best_cost - *cost.at((best_dir + 4) & 7)?) >> 10;
    Ok((best_dir as isize, var))
}

/// One block's filter, as av2_cdef_filter_fb hands it to
/// cdef_filter_block_internal.
struct Kernel {
    pri: i32,
    sec: i32,
    dir: isize,
    damping: i32,
    coeff_shift: u32,
}

impl Kernel {
    /// cdef_filter_block_internal over the w x h block at (x, y).
    fn filter(&self, src: &Source, out: &mut Plane, x: isize, y: isize, w: isize, h: isize) -> Result<()> {
        let (primary, secondary) = (self.pri != 0, self.sec != 0);
        let clip = primary && secondary;
        let pri_taps = CDEF_PRI_TAPS.at(((self.pri >> self.coeff_shift) & 1) as usize)?;
        let large = CDEF_VERY_LARGE as i32;
        for i in 0..h {
            for j in 0..w {
                let (px, py) = (x + j, y + i);
                let v = src.get(px, py)?;
                let (mut sum, mut max, mut min) = (0i32, v, v);
                let tap = |d: isize, k: usize, sign: isize| -> Result<i32> {
                    let (dy, dx) = direction(d, k)?;
                    src.get(px + sign * dx, py + sign * dy)
                };
                for k in 0..2 {
                    if primary {
                        let t = i32::from(*pri_taps.at(k)?);
                        let (p0, p1) = (tap(self.dir, k, 1)?, tap(self.dir, k, -1)?);
                        sum += t * constrain(p0 - v, self.pri, self.damping);
                        sum += t * constrain(p1 - v, self.pri, self.damping);
                        if clip {
                            for s in [p0, p1] {
                                if s != large {
                                    max = max.max(s);
                                }
                                min = min.min(s);
                            }
                        }
                    }
                    if secondary {
                        let t = i32::from(*CDEF_SEC_TAPS.at(k)?);
                        let s = [
                            tap(self.dir + 2, k, 1)?,
                            tap(self.dir + 2, k, -1)?,
                            tap(self.dir - 2, k, 1)?,
                            tap(self.dir - 2, k, -1)?,
                        ];
                        for s in s {
                            if clip {
                                if s != large {
                                    max = max.max(s);
                                }
                                min = min.min(s);
                            }
                            sum += t * constrain(s - v, self.sec, self.damping);
                        }
                    }
                }
                let mut y = v + ((8 + sum - i32::from(sum < 0)) >> 4);
                if clip {
                    y = y.clamp(min, max);
                }
                // AVM's sum and result are int16_t.
                out.set(px as usize, py as usize, y as i16 as u16)?;
            }
        }
        Ok(())
    }
}

impl FrameParse<'_, '_> {
    /// is_8x8_block_skip: whether all four luma 4x4s of the 8x8 at mi
    /// (row, col) skipped their transforms.
    fn cdef_skip_8x8(&self, row: usize, col: usize) -> Result<bool> {
        for r in row..row + 2 {
            for c in col..col + 2 {
                let i = self.grid.at(r as isize, c as isize).ok_or(Error::Invalid("CDEF block's mode info"))?;
                if !self.grid.mi(i)?.skip_txfm[0] {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// av2_cdef_compute_sb_list for a 64x64 filter block: the 8x8s (by, bx)
    /// it filters.
    fn cdef_list(&self, mi_row: usize, mi_col: usize, on_skip: bool) -> Result<Vec<(usize, usize)>> {
        let maxr = (self.f.mi_rows - mi_row).min(MI_SIZE_64X64);
        let maxc = (self.f.mi_cols - mi_col).min(MI_SIZE_64X64);
        let mut list = Vec::new();
        for r in (0..maxr).step_by(2) {
            for c in (0..maxc).step_by(2) {
                if on_skip || !self.cdef_skip_8x8(mi_row + r, mi_col + c)? {
                    list.push((r >> 1, c >> 1));
                }
            }
        }
        Ok(list)
    }

    /// av2_cdef_frame, single-threaded.
    pub(crate) fn cdef(&mut self) -> Result<()> {
        let c = self.h.frame.cdef.clone();
        if !self.h.seq.enable_cdef || !c.enable || self.h.frame.coded_lossless {
            return Ok(());
        }
        if self.h.seq.disable_loopfilters_across_tiles {
            return Err(Error::Unsupported("CDEF stopped at tile edges"));
        }
        if self.has_lossless_segment {
            return Err(Error::Unsupported("CDEF beside lossless blocks"));
        }
        let planes = self.num_planes();
        let coeff_shift = self.frame.bit_depth.saturating_sub(8);
        let (mi_rows, mi_cols) = (self.f.mi_rows, self.f.mi_cols);
        // Every read below is of the deblocked frame; every write goes to
        // the frame itself.
        let input = self.frame.planes.clone();
        for fbr in 0..mi_rows.div_ceil(MI_SIZE_64X64) {
            for fbc in 0..mi_cols.div_ceil(MI_SIZE_64X64) {
                let (mi_row, mi_col) = (fbr * MI_SIZE_64X64, fbc * MI_SIZE_64X64);
                let Some(unit) = self.grid.at(mi_row as isize, mi_col as isize) else { continue };
                let index = self.grid.mi(unit)?.cdef_strength;
                if index == -1 {
                    continue;
                }
                let index = usize::try_from(index).map_err(|_| Error::Invalid("CDEF strength index"))?;
                // [plane type] = (primary level, secondary strength)
                let split = |s: u32| {
                    let sec = (s % CDEF_SEC_STRENGTHS as u32) as i32;
                    ((s / CDEF_SEC_STRENGTHS as u32) as i32, sec + i32::from(sec == 3))
                };
                let y = split(*c.strengths.at(index)?);
                let uv = if planes > 1 { split(*c.uv_strengths.at(index)?) } else { (0, 0) };
                let zero = |s: (i32, i32)| s == (0, 0);
                if zero(y) && zero(uv) {
                    continue;
                }
                let list = self.cdef_list(mi_row, mi_col, c.on_skip_txfm)?;
                if list.is_empty() {
                    continue;
                }
                let mut dirs = [[0isize; FB]; FB];
                let mut vars = [[0i32; FB]; FB];
                for plane in 0..planes {
                    let (level, sec) = if plane == 0 { y } else { uv };
                    // Luma always runs: chroma takes its directions.
                    if plane > 0 && zero(uv) {
                        continue;
                    }
                    let (sx, sy) = self.ss(plane);
                    let src = Source {
                        plane: input.at(plane)?,
                        width: ((mi_cols * MI_SIZE) >> sx) as isize,
                        height: ((mi_rows * MI_SIZE) >> sy) as isize,
                    };
                    let (bw, bh) = ((8 >> sx) as isize, (8 >> sy) as isize);
                    let (x0, y0) = (((mi_col * MI_SIZE) >> sx) as isize, ((mi_row * MI_SIZE) >> sy) as isize);
                    if plane == 0 {
                        for &(by, bx) in &list {
                            let (d, v) = find_dir(&src, x0 + 8 * bx as isize, y0 + 8 * by as isize, coeff_shift)?;
                            *dirs.at_mut(by)?.at_mut(bx)? = d;
                            *vars.at_mut(by)?.at_mut(bx)? = v;
                        }
                    }
                    if plane == 1 && sx != sy {
                        const CONV422: [isize; 8] = [7, 0, 2, 4, 5, 6, 6, 6];
                        const CONV440: [isize; 8] = [1, 2, 2, 2, 3, 4, 6, 0];
                        for &(by, bx) in &list {
                            let d = dirs.at_mut(by)?.at_mut(bx)?;
                            *d = *(if sx == 1 { &CONV422 } else { &CONV440 }).at(*d as usize)?;
                        }
                    }
                    let pri = level << coeff_shift;
                    let damping = c.damping as i32 + coeff_shift as i32 - i32::from(plane > 0);
                    let out = self.frame.plane_mut(plane)?;
                    for &(by, bx) in &list {
                        let var = *vars.at(by)?.at(bx)?;
                        let kernel = Kernel {
                            pri: if plane > 0 { pri } else { adjust_strength(pri, var) },
                            sec: sec << coeff_shift,
                            dir: if pri != 0 { *dirs.at(by)?.at(bx)? } else { 0 },
                            damping,
                            coeff_shift,
                        };
                        kernel.filter(&src, out, x0 + bx as isize * bw, y0 + by as isize * bh, bw, bh)?;
                    }
                }
            }
        }
        let (aw, ah) = (mi_cols * MI_SIZE, mi_rows * MI_SIZE);
        for plane in 0..planes {
            let (sx, sy) = self.ss(plane);
            self.emit(Event {
                step: Step::Cdef,
                plane: plane as u8,
                x: 0,
                y: 0,
                w: (aw >> sx) as u32,
                h: (ah >> sy) as u32,
                what: "cdef",
                built: true,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The (dy, dx) taps AVM's flat offsets stand for, as the AV1 CDEF
    /// direction table lists them: direction 0 up and to the right, 2
    /// horizontal, 6 vertical, and the padding repeating 6, 7, 0 and 1.
    #[test]
    fn directions_unflatten() {
        let all: Vec<_> = (-2..10).map(|d| [direction(d, 0).ok(), direction(d, 1).ok()]).collect();
        let want = [
            [(1, 0), (2, 0)],
            [(1, 0), (2, -1)],
            [(-1, 1), (-2, 2)],
            [(0, 1), (-1, 2)],
            [(0, 1), (0, 2)],
            [(0, 1), (1, 2)],
            [(1, 1), (2, 2)],
            [(1, 0), (2, 1)],
            [(1, 0), (2, 0)],
            [(1, 0), (2, -1)],
            [(-1, 1), (-2, 2)],
            [(0, 1), (-1, 2)],
        ];
        let want: Vec<_> = want.iter().map(|[a, b]| [Some(*a), Some(*b)]).collect();
        assert_eq!(all, want);
    }
}
