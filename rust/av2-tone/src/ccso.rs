//! Cross-component sample offset: ccso_frame (ccso.c), the third of AV2's
//! loop filters.
//!
//! Each sample, luma or chroma, gets an offset looked up from the deblocked
//! luma at its position (before CDEF): the luma sample's band (its top
//! bits), and for each of two neighbours along a signaled direction whether
//! that neighbour sits above, near or below it by more than a quantizer
//! step. The frame header carries a table of offsets for every (neighbour
//! class, neighbour class, band); each CCSO unit's flag says whether the
//! plane uses it there. The offset lands on the CDEF output, clamped to the
//! bit depth.
//!
//! AVM pads the luma copy it reads by repeating its edge samples
//! (extend_ccso_border); every tap reaches less than CCSO_PADDING_SIZE past
//! the edge, so clamping the position is the same thing.
//!
//! Not here, because a key frame in scope never reaches them: lossless
//! segments (refused below, as CDEF refuses them), CCSO stopped at tile
//! edges (refused below), and the per-block local flag, which AVM sets to 1
//! for every block it decodes and only clears for an inactive superblock
//! under BRU.

use crate::avm_defs::*;
use crate::blk::At;
use crate::error::{Error, Result};
use crate::frame::{CCSO_EDGE_INTERVAL, CCSO_QUANT_SZ, CcsoPlane};
use crate::parse::FrameParse;
use crate::recon::{Event, Plane, Step};

/// CCSO_PROC_BLK_LOG2: the blocks, in the plane's samples, AVM checks a
/// unit's flag for.
const PROC: usize = 32;

/// The deblocked luma CCSO reads, edge samples repeated outward.
struct Luma<'a> {
    plane: &'a Plane,
    width: isize,
    height: isize,
}

impl Luma<'_> {
    fn get(&self, x: isize, y: isize) -> Result<i32> {
        let (x, y) = (x.clamp(0, self.width - 1), y.clamp(0, self.height - 1));
        Ok(i32::from(self.plane.get(x as usize, y as usize)?))
    }
}

/// derive_ccso_sample_pos: the two neighbours' (dy, dx) for a filter
/// support.
fn sample_pos(support: u32) -> Result<[(isize, isize); 2]> {
    Ok(match support {
        0 => [(-1, 0), (1, 0)],
        1 => [(0, -1), (0, 1)],
        2 => [(-1, -1), (1, 1)],
        3 => [(-1, 1), (1, -1)],
        4 => [(-1, -2), (1, 2)],
        5 => [(1, -2), (-1, 2)],
        6 => [(0, 2), (0, -2)],
        _ => return Err(Error::Invalid("ccso_ext_filter")),
    })
}

/// One plane's filter, from its frame header fields.
struct Filter<'a> {
    p: &'a CcsoPlane,
    thr: i32,
    pos: [(isize, isize); 2],
    /// Neighbour classes per neighbour: 1 for band-only, else 3 or 2.
    intervals: usize,
    max_val: i32,
    bit_depth: u32,
}

impl Filter<'_> {
    /// cal_filter_support: a neighbour's class from its difference.
    fn class(&self, d: i32) -> usize {
        if self.p.edge_clf == 0 {
            if d > self.thr {
                2
            } else if d < -self.thr {
                0
            } else {
                1
            }
        } else {
            usize::from(d >= -self.thr)
        }
    }

    /// The offset for the sample whose luma is at (lx, ly).
    fn offset(&self, luma: &Luma, lx: isize, ly: isize) -> Result<i32> {
        let c = luma.get(lx, ly)?;
        let (c0, c1) = if self.p.bo_only {
            (0, 0)
        } else {
            let [(dy0, dx0), (dy1, dx1)] = self.pos;
            (self.class(luma.get(lx + dx0, ly + dy0)? - c), self.class(luma.get(lx + dx1, ly + dy1)? - c))
        };
        let band = if self.p.max_band_log2 == 0 { 0 } else { (c >> (self.bit_depth - self.p.max_band_log2)) as usize };
        // The header reads the table with d0 outermost and band innermost.
        let bands = 1usize << self.p.max_band_log2;
        Ok(*self.p.offsets.at((c0 * self.intervals + c1) * bands + band)?)
    }
}

impl FrameParse<'_, '_> {
    /// Whether ccso_frame runs: the deblocked luma it reads, if so.
    pub(crate) fn ccso_source(&self) -> Result<Option<Plane>> {
        let used =
            self.h.seq.enable_ccso && !self.h.frame.coded_lossless && self.h.frame.ccso.planes.iter().any(|p| p.enable);
        Ok(if used { Some(self.frame.plane(0)?.clone()) } else { None })
    }

    /// ccso_frame, single-threaded, reading `luma` (the frame after
    /// deblocking, before CDEF).
    pub(crate) fn ccso(&mut self, luma: &Plane) -> Result<()> {
        if self.h.seq.disable_loopfilters_across_tiles {
            return Err(Error::Unsupported("CCSO stopped at tile edges"));
        }
        if self.has_lossless_segment {
            return Err(Error::Unsupported("CCSO beside lossless blocks"));
        }
        let c = self.h.frame.ccso.clone();
        let bit_depth = self.frame.bit_depth;
        let (mi_rows, mi_cols) = (self.f.mi_rows, self.f.mi_cols);
        let (lw, lh) = (mi_cols * MI_SIZE, mi_rows * MI_SIZE);
        let src = Luma { plane: luma, width: lw as isize, height: lh as isize };
        let blk_log2 = c.blk_size_log2 as usize;
        for (plane, p) in c.planes.iter().enumerate() {
            if !p.enable {
                continue;
            }
            let filter = Filter {
                p,
                thr: i32::from(*CCSO_QUANT_SZ.at(p.scale_idx as usize)?.at(p.quant_idx as usize)?),
                pos: sample_pos(p.ext_filter_support)?,
                intervals: if p.bo_only { 1 } else { *CCSO_EDGE_INTERVAL.at(p.edge_clf as usize)? },
                max_val: (1 << bit_depth) - 1,
                bit_depth,
            };
            let (sx, sy) = self.ss(plane);
            let (pw, ph) = (lw >> sx, lh >> sy);
            // A unit's flag sits on the first block of the unit, in mi.
            let unit_mi = 1usize << (blk_log2 - MI_SIZE_LOG2);
            for by in (0..ph).step_by(PROC) {
                for bx in (0..pw).step_by(PROC) {
                    let (ur, uc) = (unit_mi * (by >> (blk_log2 - sy)), unit_mi * (bx >> (blk_log2 - sx)));
                    let rec = self.grid.at(ur as isize, uc as isize).ok_or(Error::Invalid("CCSO unit's mode info"))?;
                    if *self.grid.mi(rec)?.ccso_blk.at(plane)? == 0 {
                        continue;
                    }
                    let out = self.frame.plane_mut(plane)?;
                    for y in by..(by + PROC).min(ph) {
                        for x in bx..(bx + PROC).min(pw) {
                            let off = filter.offset(&src, (x << sx) as isize, (y << sy) as isize)?;
                            let v = (i32::from(out.get(x, y)?) + off).clamp(0, filter.max_val);
                            out.set(x, y, v as u16)?;
                        }
                    }
                }
            }
        }
        for plane in 0..self.num_planes() {
            let (sx, sy) = self.ss(plane);
            self.emit(Event {
                step: Step::Ccso,
                plane: plane as u8,
                x: 0,
                y: 0,
                w: (lw >> sx) as u32,
                h: (lh >> sy) as u32,
                what: "ccso",
                built: true,
            })?;
        }
        Ok(())
    }
}
