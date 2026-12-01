//! The deblocking filter: av2_loop_filter_frame (av2_loopfilter.c) and its
//! kernels (avm_dsp/loopfilter.c), the first of AV2's loop filters.
//!
//! Each 4-sample edge segment on a transform or prediction boundary gets a
//! filter length from the smaller transform on its two sides and thresholds
//! from both sides' quantizers; the kernel then decides how many samples to
//! touch from the second derivatives across the edge and moves them along a
//! ramp. AVM visits superblocks in raster order, filtering each one's
//! vertical edges and then the previous one's horizontal edges, and it
//! carries an edge's parameters across rows (or columns) while they cannot
//! change; this port keeps that order and that caching.
//!
//! Not here, because a key frame in scope never reaches them: lossless
//! blocks (refused by the parse), transform partitions (refused), sub-PU
//! edges (inter prediction modes only), and filtering limited at tile edges
//! (refused below).

use crate::avm_defs::*;
use crate::blk::{At, t};
use crate::block::Mi;
use crate::error::{Error, Result};
use crate::parse::FrameParse;
use crate::recon::{Event, Step};

/// One edge segment's filter (AV2_DEBLOCKING_PARAMETERS).
#[derive(Debug, Clone, Copy, Default)]
struct Params {
    len_neg: usize,
    len_pos: usize,
    q: i32,
    side: i32,
}

/// The per-plane facts av2_filter_block_plane_* reads from plane_ptr.
#[derive(Clone, Copy)]
struct PlaneInfo {
    plane: usize,
    sx: usize,
    sy: usize,
    /// pd->dst.width and height: the buffer's, rounded up to a multiple of 8.
    width: usize,
    height: usize,
}

/// df_quant_from_qindex.
fn df_quant(q: i32, bd: u32) -> Result<i32> {
    let step = crate::dequant::get_q(q, 0, bd)?;
    Ok(((step + (1 << (QUANT_TABLE_BITS - 1))) >> QUANT_TABLE_BITS) >> 6)
}

/// df_side_from_qindex, from its table.
fn df_side(q: i32, bd: u32) -> Result<i32> {
    let qi = (q - 24 * (bd as i32 - 8)).clamp(0, 295) as usize;
    Ok(i32::from(*DF_SIDE.at(((bd - 8) / 2) as usize)?.at(qi)?))
}

/// filt_choice_highbd: how many samples on each side to modify, from the
/// first (`s`) and last (`t`) of the 4 lines across the edge. `at(k)` reads
/// sample k (negative before the edge) on a line.
fn filt_choice(
    s: &dyn Fn(isize) -> Result<i32>,
    t: &dyn Fn(isize) -> Result<i32>,
    max_neg: usize,
    max_pos: usize,
    q: i32,
    side: i32,
) -> Result<usize> {
    if q == 0 || side == 0 {
        return Ok(0);
    }
    let mneg = if max_neg == 0 { 0 } else { max_neg as isize / 2 - 1 };
    let mpos = max_pos as isize / 2 - 1;
    if mpos < 1 || mpos < mneg {
        return Ok(0);
    }
    let d2 = |f: &dyn Fn(isize) -> Result<i32>, a: isize| -> Result<i32> {
        Ok((f(a)? - (f(a + 1)? << 1) + f(a + 2)?).abs())
    };
    let both = |a: isize| -> Result<i32> { Ok((d2(s, a)? + d2(t, a)? + 1) >> 1) };
    // second_deriv[-2], [1], [-1], [0]
    let dm2 = both(-3)?;
    let d1 = both(0)?;
    if dm2 > side || d1 > side {
        return Ok(0);
    }
    if mpos == 1 {
        return Ok(1);
    }
    let side2 = side >> 2;
    let dm1 = both(-2)?;
    let d0 = both(-1)?;
    if dm2 > side2 || d1 > side2 || dm1 + d0 > q * DF_6_THRESH as i32 {
        return Ok(1);
    }
    let side3 = side >> FILT_8_THRESH_SHIFT;
    let mut mask = dm2 > side3 || d1 > side3 || dm1 + d0 > q * DF_8_THRESH as i32;
    // How far a side departs from a straight line over `dist` samples.
    let ends = |dist: isize, neg: bool| -> Result<i32> {
        let line = |f: &dyn Fn(isize) -> Result<i32>| -> Result<i32> {
            Ok(if neg {
                ((f(-1)? - f(-dist - 1)?) - dist as i32 * (f(-1)? - f(-2)?)).abs()
            } else {
                ((f(0)? - f(dist)?) - dist as i32 * (f(0)? - f(1)?)).abs()
            })
        };
        Ok((line(s)? + line(t)? + 1) >> 1)
    };
    let mut end_thresh = (side * 3) >> 4;
    if mneg > 2 {
        mask |= ends(3, true)? > end_thresh;
    }
    mask |= ends(3, false)? > end_thresh;
    if mask {
        return Ok(2);
    }
    if mpos == 3 {
        return Ok(3);
    }
    let transition = (dm1 + d0) << DF_Q_THRESH_SHIFT;
    let mut dist: isize = 4;
    while dist < MAX_DBL_FLT_LEN as isize + 1 {
        let q4 = q * i32::from(*Q_FIRST.at((dist - 4) as usize)?);
        mask |= transition > q4;
        end_thresh = (side * dist as i32) >> 4;
        let d = if dist == 8 { 7 } else { dist };
        if mneg >= d {
            mask |= ends(d, true)? > end_thresh;
        }
        mask |= ends(d, false)? > end_thresh;
        if mask {
            return Ok(if dist == 4 { 3 } else { dist as usize - 2 });
        }
        if mpos <= dist {
            return Ok(((dist >> 1) << 1) as usize);
        }
        dist += 2;
    }
    Ok(MAX_DBL_FLT_LEN)
}

impl FrameParse<'_, '_> {
    /// The record at luma 4x4 (row, col), if that 4x4 was coded.
    fn grid_mi(&self, row: usize, col: usize) -> Option<(usize, &Mi)> {
        let i = self.grid.at(row as isize, col as isize)?;
        Some((i, self.grid.mi(i).ok()?))
    }

    /// get_mi_location and get_mi_location_from_collocated_mi: the record
    /// that holds `plane`'s parameters at sample (x, y) of the plane, and the
    /// luma 4x4 the sample falls in.
    fn lf_mi(&self, p: &PlaneInfo, x: usize, y: usize) -> Option<(&Mi, usize, usize)> {
        let (row, col) = ((y << p.sy) >> MI_SIZE_LOG2, (x << p.sx) >> MI_SIZE_LOG2);
        let (_, m) = self.grid_mi(row, col)?;
        if p.plane == 0 {
            return Some((m, row, col));
        }
        let s = &self.h.seq;
        if s.enable_sdp && !s.monochrome && m.region_type == INTRA_REGION {
            let (_, tl) = self.grid_mi(m.chroma_mi_row_start, m.chroma_mi_col_start)?;
            return Some((tl, row, col));
        }
        let cr = m.chroma_ref;
        if !cr.is_chroma_ref {
            let r = (cr.mi_row_base + t(&MI_SIZE_HIGH, cr.bsize_base).ok()? - 1).min(self.f.mi_rows - 1);
            let c = (cr.mi_col_base + t(&MI_SIZE_WIDE, cr.bsize_base).ok()? - 1).min(self.f.mi_cols - 1);
            let (_, br) = self.grid_mi(r, c)?;
            return Some((br, row, col));
        }
        Some((m, row, col))
    }

    /// The tree a record's plane belongs to: dual trees in an intra region.
    fn lf_tree(&self, m: &Mi, plane: usize) -> usize {
        if self.h.seq.enable_sdp && m.region_type == INTRA_REGION {
            if plane == 0 { LUMA_PART } else { CHROMA_PART }
        } else {
            SHARED_PART
        }
    }

    /// get_bsize_base_from_tree_type.
    fn lf_bsize_base(m: &Mi, tree: usize, plane: usize) -> usize {
        let [luma, chroma] = m.sb_type;
        match (tree, plane > 0) {
            (SHARED_PART, true) => m.chroma_ref.bsize_base,
            (SHARED_PART, false) | (LUMA_PART, _) => luma,
            _ => chroma,
        }
    }

    /// get_chroma_start_location.
    fn chroma_start(m: &Mi, tree: usize) -> (usize, usize) {
        if tree == SHARED_PART {
            (m.chroma_ref.mi_row_base, m.chroma_ref.mi_col_base)
        } else {
            (m.chroma_mi_row_start, m.chroma_mi_col_start)
        }
    }

    /// get_plane_block_size.
    fn plane_bsize(b: usize, sx: usize, sy: usize) -> Result<usize> {
        Ok(*SS_SIZE_LOOKUP.at(b)?.at(sx)?.at(sy)? as usize)
    }

    /// get_transform_size: the transform size across the edge at luma 4x4
    /// (row, col), and whether a transform starts there.
    fn lf_tx(&self, m: &Mi, vert: bool, row: usize, col: usize, p: &PlaneInfo, tree: usize) -> Result<(usize, bool)> {
        let base = Self::lf_bsize_base(m, tree, p.plane);
        let edge = |tx: usize, rel_row: usize, rel_col: usize| -> Result<bool> {
            let (coord, unit) =
                if vert { (rel_col, t(&TX_SIZE_WIDE_UNIT, tx)?) } else { (rel_row, t(&TX_SIZE_HIGH_UNIT, tx)?) };
            Ok(coord & (unit - 1) == 0)
        };
        let (tx, tu_edge) = if p.plane > 0 {
            let tx = t(&MAX_TXSIZE_RECT_LOOKUP, Self::plane_bsize(base, p.sx, p.sy)?)?;
            let (r0, c0) = Self::chroma_start(m, tree);
            let rel = |a: usize, b: usize, s: usize| {
                a.checked_sub(b).map(|d| d >> s).ok_or(Error::Invalid("deblocking position"))
            };
            (tx, edge(tx, rel(row, r0, p.sy)?, rel(col, c0, p.sx)?)?)
        } else {
            let sb = *m.sb_type.at(usize::from(tree == CHROMA_PART))?;
            // TX_PARTITION_NONE: the parse refuses any other.
            let tx = t(&MAX_TXSIZE_RECT_LOOKUP, sb)?;
            let rel = |a: usize, b: usize| a.checked_sub(b).ok_or(Error::Invalid("deblocking position"));
            (tx, edge(tx, rel(row, m.mi_row_start)?, rel(col, m.mi_col_start)?)?)
        };
        let dir_tx = if vert { t(&TXSIZE_HORZ_MAP, tx)? } else { t(&TXSIZE_VERT_MAP, tx)? };
        Ok((dir_tx, tu_edge))
    }

    /// get_remaining_mi_size: how many more 4x4s along the edge share these
    /// parameters (the rest of the block).
    fn lf_remaining(m: &Mi, vert: bool, x: usize, y: usize, p: &PlaneInfo, tree: usize) -> Result<i64> {
        let cur = (if vert { y } else { x } >> MI_SIZE_LOG2) as i64;
        let start = if p.plane == 0 {
            if vert { m.mi_row_start } else { m.mi_col_start }
        } else {
            let (r, c) = Self::chroma_start(m, tree);
            if vert { r >> p.sy } else { c >> p.sx }
        } as i64;
        let pb = Self::plane_bsize(Self::lf_bsize_base(m, tree, p.plane), p.sx, p.sy)?;
        let off = if vert { t(&MI_SIZE_HIGH, pb)? } else { t(&MI_SIZE_WIDE, pb)? } as i64;
        Ok(start + off - cur)
    }

    /// final_qindex_ac for a record's plane (get_qindex_with_offsets).
    fn lf_qindex(&self, m: &Mi, plane: usize) -> Result<i32> {
        let q = &self.h.frame.quant;
        let s = &self.h.seq;
        let seg_q = *q.qindex.at(m.segment_id)? as i32;
        let (delta, base) = match plane {
            0 => (0, 0),
            1 => (q.u_ac_delta_q, s.base_uv_ac_delta_q),
            _ => (q.v_ac_delta_q, s.base_uv_ac_delta_q),
        };
        let maxq = match s.bit_depth {
            8 => MAXQ_8_BITS,
            10 => MAXQ_10_BITS,
            _ => MAXQ,
        } as i32;
        Ok(if seg_q == 0 && delta + base <= 0 { 0 } else { (seg_q + base + delta).clamp(1, maxq) })
    }

    /// av2_get_filter_q and av2_get_filter_side for a record.
    fn lf_thresholds(&self, m: &Mi, plane: usize, vert: bool) -> Result<(i32, i32)> {
        let d = &self.h.frame.deblock;
        let offset = DF_DELTA_SCALE as i32
            * match plane {
                0 => *d.delta_q_luma.at(usize::from(!vert))?,
                1 => d.delta_q_u,
                _ => d.delta_q_v,
            };
        let bd = self.h.seq.bit_depth;
        let q = self.lf_qindex(m, plane)? + offset;
        Ok((df_quant(q, bd)?, df_side(q, bd)?))
    }

    /// set_lpf_parameters for the edge segment at (x, y), whose neighbour
    /// across the edge starts at (prev_x, prev_y). `cached` is the count of
    /// further segments the last parameters still hold for.
    #[allow(clippy::too_many_arguments)]
    fn lf_params(
        &self,
        params: &mut Params,
        prev: (usize, usize),
        vert: bool,
        x: usize,
        y: usize,
        p: &PlaneInfo,
        tx_cache: usize,
        cached: &mut i64,
    ) -> Result<Option<usize>> {
        if *cached != 0 {
            *cached -= 1;
            return Ok(Some(tx_cache));
        }
        params.len_neg = 0;
        params.len_pos = 0;
        if x >= p.width || y >= p.height {
            return Ok(Some(TX_4X4));
        }
        let Some((m, mi_row, mi_col)) = self.lf_mi(p, x, y) else { return Ok(None) };
        let tree = self.lf_tree(m, p.plane);
        let plane_type = usize::from(tree != SHARED_PART && p.plane > 0);
        let (ts, tu_edge) = self.lf_tx(m, vert, mi_row, mi_col, p, tree)?;
        let sb_plane = Self::plane_bsize(self.sb_size, p.sx, p.sy)?;
        let mut size_prev = t(&MI_SIZE_HIGH, sb_plane)? as i64;
        if !tu_edge {
            return Ok(Some(ts));
        }
        let (cq, cs) = self.lf_thresholds(m, p.plane, vert)?;
        let skipped = *m.skip_txfm.at(plane_type)? && m.is_inter(tree);
        let coord = if vert { x } else { y };
        if coord != 0 {
            let Some((mp, pr, pc)) = self.lf_mi(p, prev.0, prev.1) else { return Ok(None) };
            let ptree = self.lf_tree(mp, p.plane);
            let (pts, _) = self.lf_tx(mp, vert, pr, pc, p, ptree)?;
            size_prev = Self::lf_remaining(mp, vert, x, y, p, ptree)?;
            let (pq, ps) = self.lf_thresholds(mp, p.plane, vert)?;
            // get_pu_starting_cooord
            let pu_mi = if p.plane == 0 {
                if vert { m.mi_col_start } else { m.mi_row_start }
            } else {
                let (r, c) = Self::chroma_start(m, tree);
                if vert { c } else { r }
            };
            let pu_start = (pu_mi * MI_SIZE) >> if vert { p.sx } else { p.sy };
            let pu_edge = coord == pu_start;
            let b64 = Self::plane_bsize(BLOCK_64X64, p.sx, p.sy)?;
            let horz_sb_edge = !vert && coord & (t(&BLOCK_SIZE_HIGH, b64)? - 1) == 0;
            let sb_w = t(&BLOCK_SIZE_WIDE, sb_plane)?;
            let tiles = &self.h.frame.tiles;
            let vert_tile_edge = vert
                && (1..tiles.cols as usize)
                    .any(|i| tiles.col_start_sb.get(i).is_some_and(|&c| c as usize * sb_w == coord));
            if ((cq != 0 && cs != 0) || (pq != 0 && ps != 0)) && (!skipped || pu_edge) {
                let mut clipped = ts;
                let (limit, cap) = if p.plane == 0 { (16, TX_16X16) } else { (8, TX_8X8) };
                if (vert && p.width < x + limit) || (!vert && p.height < y + limit) {
                    clipped = clipped.min(cap);
                }
                let min_ts = clipped.min(pts);
                let chroma = p.plane != 0;
                let edge = horz_sb_edge || vert_tile_edge;
                (params.len_neg, params.len_pos) = if min_ts == TX_4X4 {
                    (4, 4)
                } else if min_ts == TX_8X8 {
                    if chroma && edge { (6, 8) } else { (8, 8) }
                } else if min_ts == TX_16X16 {
                    if !chroma {
                        (14, 14)
                    } else if edge {
                        (6, 10)
                    } else {
                        (10, 10)
                    }
                } else if edge {
                    if chroma { (6, 10) } else { (14, 18) }
                } else if chroma {
                    (10, 10)
                } else {
                    (18, 18)
                };
                let avg = |a: i32, b: i32| {
                    if a != 0 && b != 0 {
                        (a + b + 1) >> 1
                    } else if a != 0 {
                        a
                    } else {
                        b
                    }
                };
                params.q = avg(cq, pq);
                params.side = avg(cs, ps);
            }
        }
        let size_cur = Self::lf_remaining(m, vert, x, y, p, tree)?;
        *cached = size_prev.min(size_cur) - 1;
        Ok(Some(ts))
    }

    /// avm_highbd_lpf_{vertical,horizontal}_generic: the 4 lines of one edge
    /// segment at (x, y).
    fn lf_segment(&mut self, p: &PlaneInfo, x: usize, y: usize, vert: bool, prm: &Params) -> Result<()> {
        let bd = self.h.seq.bit_depth;
        let plane = self.frame.plane_mut(p.plane)?;
        // Sample k across the edge on line `l` of the segment.
        let pos = |l: usize, k: isize| -> Result<(usize, usize)> {
            let (px, py) = if vert { (x as isize + k, (y + l) as isize) } else { ((x + l) as isize, y as isize + k) };
            Ok((
                usize::try_from(px).map_err(|_| Error::Invalid("deblocking outside the frame"))?,
                usize::try_from(py).map_err(|_| Error::Invalid("deblocking outside the frame"))?,
            ))
        };
        let filter = {
            let pl = &*plane;
            let read = |l: usize| {
                move |k: isize| -> Result<i32> {
                    let (a, b) = pos(l, k)?;
                    Ok(i32::from(pl.get(a, b)?))
                }
            };
            let (s, tl) = (read(0), read(3));
            filt_choice(&s, &tl, prm.len_neg, prm.len_pos, prm.q, prm.side)?
        };
        let filt_neg = (prm.len_neg as isize >> 1) - 1;
        let (wneg, wpos) = ((filter as isize).min(filt_neg), filter as isize);
        if wneg < 1 || wpos < 1 {
            return Ok(());
        }
        let width = wneg.max(wpos) as usize;
        let max = (1i32 << bd) - 1;
        for l in 0..4 {
            let get = |k: isize| -> Result<i32> {
                let (a, b) = pos(l, k)?;
                Ok(i32::from(plane.get(a, b)?))
            };
            let mut dm2 = (3 * (get(0)? - get(-1)?) - (get(1)? - get(-2)?)) * 4;
            let lim = prm.q * i32::from(*Q_THRESH_MULTS.at(width - 1)?);
            dm2 = dm2.clamp(-lim, lim);
            let shift = 3 + DF_SHIFT as u32;
            let round = |v: i32| (v + (1 << (shift - 1))) >> shift;
            let dneg = dm2 * i32::from(*W_MULT.at(wneg as usize - 1)?);
            let dpos = dm2 * i32::from(*W_MULT.at(wpos as usize - 1)?);
            let mut out = Vec::with_capacity(16);
            for i in 0..wneg {
                out.push((-i - 1, (get(-i - 1)? + round(dneg * (wneg - i) as i32)).clamp(0, max)));
            }
            for i in 0..wpos {
                out.push((i, (get(i)? - round(dpos * (wpos - i) as i32)).clamp(0, max)));
            }
            for (k, v) in out {
                let (a, b) = pos(l, k)?;
                plane.set(a, b, v as u16)?;
            }
        }
        Ok(())
    }

    /// av2_filter_block_plane_vert or _horz for the superblock at
    /// (mi_row, mi_col).
    fn lf_superblock(&mut self, p: &PlaneInfo, mi_row: usize, mi_col: usize, vert: bool) -> Result<()> {
        let d = &self.h.frame.deblock;
        if p.plane == 0 && !*d.apply.at(usize::from(!vert))? {
            return Ok(());
        }
        let mib = self.mib_size;
        let (yr, xr) = (mib >> p.sy, mib >> p.sx);
        let mut params = [Params::default(); MAX_MIB_SIZE];
        let mut txs = [TX_4X4; MAX_MIB_SIZE];
        let mut cached = [0i64; MAX_MIB_SIZE];
        let (outer, inner) = if vert { (yr, xr) } else { (xr, yr) };
        for o in 0..outer {
            let mut prev = if vert {
                if mi_col == 0 { 0 } else { ((mi_col - 1) * MI_SIZE) >> p.sx }
            } else if mi_row == 0 {
                0
            } else {
                ((mi_row - 1) * MI_SIZE) >> p.sy
            };
            let mut i = 0;
            while i < inner {
                let (xi, yi) = if vert { (i, o) } else { (o, i) };
                let x = ((mi_col * MI_SIZE) >> p.sx) + xi * MI_SIZE;
                let y = ((mi_row * MI_SIZE) >> p.sy) + yi * MI_SIZE;
                let prev_xy = if vert { (prev, y) } else { (x, prev) };
                let mut prm = *params.at(i)?;
                let tx_cache = *txs.at(i)?;
                let mut c = *cached.at(i)?;
                let tx = match self.lf_params(&mut prm, prev_xy, vert, x, y, p, tx_cache, &mut c)? {
                    Some(tx) => tx,
                    None => {
                        prm.len_neg = 0;
                        prm.len_pos = 0;
                        TX_4X4
                    }
                };
                *params.at_mut(i)? = prm;
                *cached.at_mut(i)? = c;
                if prm.len_neg != 0 || prm.len_pos != 0 {
                    self.lf_segment(p, x, y, vert, &prm)?;
                }
                prev = if vert { x } else { y };
                *txs.at_mut(i)? = tx;
                i += if vert { t(&TX_SIZE_WIDE_UNIT, tx)? } else { t(&TX_SIZE_HIGH_UNIT, tx)? };
            }
        }
        Ok(())
    }

    /// av2_loop_filter_frame (loop_filter_rows with combine_vert_horz_lf),
    /// then each plane handed to the hook.
    pub(crate) fn deblock(&mut self) -> Result<()> {
        let d = self.h.frame.deblock.clone();
        if !d.apply[0] && !d.apply[1] {
            return Ok(());
        }
        if self.h.seq.disable_loopfilters_across_tiles {
            return Err(Error::Unsupported("deblocking stopped at tile edges"));
        }
        let (aw, ah) = (((self.h.frame.width as usize) + 7) & !7, ((self.h.frame.height as usize) + 7) & !7);
        let planes = self.num_planes();
        let mib = self.mib_size;
        for plane in 0..planes {
            let on = match plane {
                0 => d.apply[0] || d.apply[1],
                1 => d.apply_u,
                _ => d.apply_v,
            };
            if !on {
                continue;
            }
            let (sx, sy) = self.ss(plane);
            let p = PlaneInfo { plane, sx, sy, width: aw >> sx, height: ah >> sy };
            for mi_row in (0..self.f.mi_rows).step_by(mib) {
                let mut mi_col = 0;
                while mi_col < self.f.mi_cols {
                    self.lf_superblock(&p, mi_row, mi_col, true)?;
                    if mi_col >= mib {
                        self.lf_superblock(&p, mi_row, mi_col - mib, false)?;
                    }
                    mi_col += mib;
                }
                self.lf_superblock(&p, mi_row, mi_col - mib, false)?;
            }
        }
        for plane in 0..planes {
            let (sx, sy) = self.ss(plane);
            self.emit(Event {
                step: Step::Deblock,
                plane: plane as u8,
                x: 0,
                y: 0,
                w: (aw >> sx) as u32,
                h: (ah >> sy) as u32,
                what: "deblock",
                built: true,
            })?;
        }
        Ok(())
    }
}
