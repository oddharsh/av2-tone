//! Block vectors for intra block copy: the candidate list AVM builds for an
//! intrabc block (av2_find_mv_refs with INTRA_FRAME, mvref_common.c), the
//! reference vector bank it reads and every block updates, and assign_dv
//! (decodemv.c), which adds the coded difference.
//!
//! Only the parts an intra frame reaches are here. An intrabc block's
//! candidates are its intrabc neighbours, so of setup_ref_mv_list's branches
//! only the single-reference one applies: no temporal candidates (they skip
//! intrabc), no warp models, no derived candidates (those need an inter
//! reference), and no global motion vector (it isn't added for intrabc).
//! What remains is the spatial scan, the DRL reorder, the bank, a clamp,
//! and AVM's four default vectors.

use crate::avm_defs::*;
use crate::blk::{At, t};
use crate::block::Xd;
use crate::error::{Error, Result};
use crate::parse::FrameParse;

/// ADJACENT_SMVP_WEIGHT and OTHER_SMVP_WEIGHT (static in mvref_common.c).
const ADJACENT_WEIGHT: u16 = 1;
const OTHER_WEIGHT: u16 = 0;
/// SB_TO_RMB_UNITS_LOG2, BANK_1ST_UNIT_UPDATE_COUNT and
/// BANK_UNIT_MAX_ALLOWED_LEFTOVER_UPDATES (the same file).
const SB_TO_RMB_UNITS_LOG2: usize = 3;
const BANK_1ST_UNIT_UPDATE_COUNT: i32 = 4;
const BANK_UNIT_MAX_LEFTOVER: i32 = 16;
/// The bank list every reference but the first six single ones shares,
/// INTRA_FRAME's among them (get_rmb_list_index).
const OTHERS: usize = REF_MV_BANK_LIST_NUM - 1;

/// A vector in 1/8 pel: (row, col).
pub(crate) type Mv = (i32, i32);

/// REF_MV_BANK: the last few vectors coded in this superblock row, per list.
#[derive(Debug, Clone, Default)]
pub(crate) struct RefMvBank {
    buf: [[Mv; REF_MV_BANK_SIZE]; REF_MV_BANK_LIST_NUM],
    /// rmb_ref_frame: for the shared list, each entry's reference.
    ref_frame: [usize; REF_MV_BANK_SIZE],
    count: [usize; REF_MV_BANK_LIST_NUM],
    start: [usize; REF_MV_BANK_LIST_NUM],
    remain_hits: i32,
    unit_hits: i32,
    sb_hits: i32,
}

impl RefMvBank {
    /// av2_reset_refmv_bank, as an intra frame runs it at each superblock.
    pub(crate) fn reset_superblock(&mut self) {
        self.sb_hits = 0;
        self.remain_hits = 0;
        self.unit_hits = 0;
    }
}

/// One candidate: its vector and weight.
#[derive(Debug, Clone, Copy)]
struct Cand {
    mv: Mv,
    weight: u16,
}

/// A candidate list and setup_ref_mv_list's drl_pr_count, the budget for
/// duplicate checks.
struct Stack {
    c: Vec<Cand>,
    pr_count: usize,
}

impl Stack {
    /// The single-reference branch of add_ref_mv_candidate: a duplicate adds
    /// its weight, a new vector is appended.
    fn add(&mut self, mv: Mv, weight: u16) {
        if self.pr_count < MAX_PR_NUM {
            for c in &mut self.c {
                self.pr_count += 1;
                if c.mv == mv {
                    c.weight = c.weight.wrapping_add(weight);
                    return;
                }
            }
        }
        if self.c.len() < MAX_REF_MV_STACK_SIZE {
            self.c.push(Cand { mv, weight });
        }
    }
}

/// lower_mv_precision.
fn lower_precision(mv: Mv, precision: usize) -> Mv {
    let radix = 1i32 << (MV_PRECISION_ONE_EIGHTH_PEL - precision);
    if radix == 1 {
        return mv;
    }
    let one = |v: i32| -> i32 {
        let m = v % radix;
        if m == 0 {
            return v;
        }
        let mut v = v - m;
        if m.abs() > radix >> 1 {
            v += if m > 0 { radix } else { -radix };
        }
        v.clamp(MV_LOW + radix, MV_UPP as i32 - radix)
    };
    (one(mv.0), one(mv.1))
}

/// mv_clamp_to_integer.
fn clamp_to_integer(mv: Mv) -> Mv {
    let one = |v: i32| if v < MV_LOW + 1 || v > MV_UPP as i32 - 1 { v.clamp(MV_LOW + 8, MV_UPP as i32 - 8) } else { v };
    (one(mv.0), one(mv.1))
}

impl FrameParse<'_, '_> {
    /// The intrabc neighbour's vector at (row, col) from the block, if that
    /// 4x4 is inside the tile and coded with intrabc (scan_blk_mbmi's test).
    fn candidate(&self, xd: &Xd, row: isize, col: isize) -> Option<Mv> {
        let (r, c) = (xd.mi_row as isize + row, xd.mi_col as isize + col);
        let t = self.tile;
        if r < t.mi_row_start as isize
            || c < t.mi_col_start as isize
            || r >= t.mi_row_end as isize
            || c >= t.mi_col_end as isize
        {
            return None;
        }
        let m = self.grid.mi(self.grid.at(r, c)?).ok()?;
        m.use_intrabc[0].then_some(m.mv)
    }

    fn scan_candidate(&self, xd: &Xd, s: &mut Stack, row: isize, col: isize) {
        let t = self.tile;
        let (r, c) = (xd.mi_row as isize + row, xd.mi_col as isize + col);
        if r < t.mi_row_start as isize
            || c < t.mi_col_start as isize
            || r >= t.mi_row_end as isize
            || c >= t.mi_col_end as isize
        {
            return;
        }
        let weight = if (row == -1 && col == -1) || col < -1 { OTHER_WEIGHT } else { ADJACENT_WEIGHT };
        if s.c.len() >= MAX_REF_MV_STACK_SIZE {
            return;
        }
        if let Some(mv) = self.candidate(xd, row, col) {
            s.add(mv, weight);
        }
    }

    /// is_mi_coded at an offset in the superblock, for this tree.
    fn coded(&self, row: usize, col: usize) -> Result<bool> {
        let map = self.mi_coded.at(usize::from(self.tree_type == CHROMA_PART))?;
        Ok(*map.at(row * self.mib_size + col)? == 1)
    }

    /// The candidate list for the current intrabc block, as av2_find_mv_refs
    /// leaves ref_mv_stack[INTRA_FRAME].
    pub(crate) fn intrabc_candidates(&self, xd: &Xd, bsize: usize) -> Result<Vec<Mv>> {
        let s = &self.h.seq;
        let (w, h) = (t(&MI_SIZE_WIDE, bsize)? as isize, t(&MI_SIZE_HIGH, bsize)? as isize);
        let (mi_row, mi_col) = (xd.mi_row, xd.mi_col);
        let sb = self.mib_size;
        let (mask_row, mask_col) = (mi_row & (sb - 1), mi_col & (sb - 1));
        let mi64 = t(&MI_SIZE_WIDE, BLOCK_64X64)? as isize;
        // has_bottom_left and has_top_right (mvref_common.c's own).
        let has_bl = if h > mi64 || mask_row + h as usize >= sb {
            false
        } else if mask_col == 0 {
            true
        } else {
            self.coded(mask_row + h as usize, mask_col - 1)?
        };
        let has_tr = if w > mi64 {
            false
        } else if mask_row == 0 {
            true
        } else if mask_col + w as usize >= sb {
            false
        } else {
            self.coded(mask_row - 1, mask_col + w as usize)?
        };
        // get_row_smvp_states
        let tile = self.tile;
        let up = xd.up_available;
        let left = xd.left_available;
        let above_ok = |off: isize| -> bool {
            let c = ((mi_col as isize >> 1) << 1) + off;
            up && c >= tile.mi_col_start as isize && c < tile.mi_col_end as isize
        };
        let aligned = |off: isize| ((mi_col as isize >> 1) << 1) + off - mi_col as isize;
        let states: [(bool, isize, isize); 4] = if mi_row % sb != 0 {
            [(up, -1, w - 1), (w > 1 && up, -1, 0), (has_tr, -1, w), (up && left, -1, -1)]
        } else if w <= 2 {
            [
                (above_ok(0), -1, aligned(0)),
                (false, -1, 0),
                (has_tr && above_ok(2), -1, aligned(2)),
                (above_ok(-2), -1, aligned(-2)),
            ]
        } else {
            [
                (above_ok(w - 2), -1, aligned(w - 2)),
                (above_ok(0), -1, aligned(0)),
                (has_tr && above_ok(w), -1, aligned(w)),
                (above_ok(-2), -1, aligned(-2)),
            ]
        };

        let col_adj = isize::from(w < 2 && mi_col & 1 == 1);
        let mut max_col_offset = 0;
        if left {
            max_col_offset = if w < 2 { -(2 << 1) + col_adj } else { -((MVREF_COLS as isize) << 1) + col_adj };
            max_col_offset = max_col_offset
                .clamp(tile.mi_col_start as isize - mi_col as isize, tile.mi_col_end as isize - mi_col as isize - 1);
        }
        let mut st = Stack { c: Vec::new(), pr_count: 0 };
        if left {
            self.scan_candidate(xd, &mut st, h - 1, -1);
        }
        if states[0].0 {
            self.scan_candidate(xd, &mut st, states[0].1, states[0].2);
        }
        if left && h > 1 {
            self.scan_candidate(xd, &mut st, 0, -1);
        }
        if states[1].0 {
            self.scan_candidate(xd, &mut st, states[1].1, states[1].2);
        }
        if has_bl {
            self.scan_candidate(xd, &mut st, h, -1);
        }
        if states[2].0 {
            self.scan_candidate(xd, &mut st, states[2].1, states[2].2);
        }
        if states[3].0 {
            self.scan_candidate(xd, &mut st, states[3].1, states[3].2);
        }
        let nearest = st.c.len();
        if left {
            for idx in 2..=MVREF_COLS as isize {
                let col = -(idx << 1) + 1 + col_adj;
                if col.abs() > max_col_offset.abs() {
                    continue;
                }
                for (avail, row) in [(true, h - 1), (h > 1, 0)] {
                    // is_valid_candidate: a different block from the one
                    // in the column just left.
                    let valid = match (self.cand_col_start(xd, row, col), self.cand_col_start(xd, row, -1)) {
                        (Some(a), Some(b)) => a != b,
                        (Some(_), None) => true,
                        _ => false,
                    };
                    if avail && valid {
                        self.scan_candidate(xd, &mut st, row, col);
                    }
                }
            }
        }
        // The DRL reorder; TMVP is never high priority in an intra frame.
        let reorder = s.enable_drl_reorder as usize == DRL_REORDER_ALWAYS
            || (s.enable_drl_reorder as usize == DRL_REORDER_CONSTRAINT && nearest >= 4);
        if reorder && nearest > 1 {
            let mut best = 0;
            for i in 1..nearest {
                if st.c.at(i)?.weight > st.c.at(best)?.weight {
                    best = i;
                }
            }
            st.c.swap(0, best);
        }

        let limit = self.h.frame.max_bvp_drl_bits as usize + 1;
        let (bw_px, bh_px) = ((w as i32) << MI_SIZE_LOG2, (h as i32) << MI_SIZE_LOG2);
        if s.enable_refmvbank && st.c.len() < limit {
            // add_ref_mv_bank_candidates and check_rmb_cand
            let bank = &self.mv_bank;
            let (count, start) = (*bank.count.at(OTHERS)?, *bank.start.at(OTHERS)?);
            let fw = ((self.h.frame.width as i32) + 7) & !7;
            let fh = ((self.h.frame.height as i32) + 7) & !7;
            for k in 0..count {
                if st.c.len() >= limit {
                    break;
                }
                let idx = (start + count - 1 - k) % REF_MV_BANK_SIZE;
                if *bank.ref_frame.at(idx)? != INTRA_FRAME {
                    continue;
                }
                let mv = *bank.buf.at(OTHERS)?.at(idx)?;
                let mut dup = false;
                if st.pr_count < MAX_PR_NUM {
                    for c in &st.c {
                        st.pr_count += 1;
                        if c.mv == mv {
                            dup = true;
                            break;
                        }
                    }
                }
                if dup {
                    continue;
                }
                let x = (mi_col as i32) * MI_SIZE as i32 + mv.1 / 8;
                let y = (mi_row as i32) * MI_SIZE as i32 + mv.0 / 8;
                if x <= -bw_px || y <= -bh_px || x >= fw || y >= fh {
                    continue;
                }
                st.c.push(Cand { mv, weight: REF_CAT_LEVEL as u16 });
            }
        }
        // clamp_mv_ref, against the block's distance to each frame edge.
        let to_left = -((mi_col as i64 * MI_SIZE as i64) * 8);
        let to_top = -((mi_row as i64 * MI_SIZE as i64) * 8);
        let border = MV_BORDER as i64;
        let (bw8, bh8) = (i64::from(bw_px) * 8, i64::from(bh_px) * 8);
        for c in &mut st.c {
            c.mv.1 = (i64::from(c.mv.1)).clamp(to_left - bw8 - border, xd.mb_to_right_edge + bw8 + border) as i32;
            c.mv.0 = (i64::from(c.mv.0)).clamp(to_top - bh8 - border, xd.mb_to_bottom_edge + bh8 + border) as i32;
        }
        // The default vectors, without a duplicate check.
        let (sbw, sbh) = (t(&BLOCK_SIZE_WIDE, self.sb_size)? as i32, t(&BLOCK_SIZE_HIGH, self.sb_size)? as i32);
        let defaults = [(-sbh, 0), (0, -sbw - INTRABC_DELAY_PIXELS as i32), (-bh_px, 0), (0, -bw_px)];
        for (r, c) in defaults.into_iter().take(limit) {
            if st.c.len() >= limit {
                break;
            }
            st.c.push(Cand { mv: (r * 8, c * 8), weight: REF_CAT_LEVEL as u16 });
        }
        Ok(st.c.into_iter().map(|c| c.mv).collect())
    }

    /// mi_col_start of the block at (row, col) from the current one, when
    /// that 4x4 is inside the tile.
    fn cand_col_start(&self, xd: &Xd, row: isize, col: isize) -> Option<usize> {
        let (r, c) = (xd.mi_row as isize + row, xd.mi_col as isize + col);
        let t = self.tile;
        if r < t.mi_row_start as isize
            || c < t.mi_col_start as isize
            || r >= t.mi_row_end as isize
            || c >= t.mi_col_end as isize
        {
            return None;
        }
        Some(self.grid.mi(self.grid.at(r, c)?).ok()?.mi_col_start)
    }

    /// read_intrabc_info's vector: the chosen candidate, then assign_dv.
    pub(crate) fn intrabc_vector(&self, xd: &Xd, bsize: usize) -> Result<Mv> {
        let m = self.grid.mi(xd.cur)?;
        let cands = self.intrabc_candidates(xd, bsize)?;
        let r = *cands.at(m.intrabc_drl_idx)?;
        if r == (0, 0) {
            return Err(Error::Invalid("intrabc reference vector of zero"));
        }
        let mv = if m.intrabc_mode == 1 {
            r
        } else {
            let low = if m.pb_mv_precision < MV_PRECISION_HALF_PEL { lower_precision(r, m.pb_mv_precision) } else { r };
            (low.0 + m.mv_diff.0, low.1 + m.mv_diff.1)
        };
        Ok(clamp_to_integer(mv))
    }

    /// decide_rmb_unit_update_count.
    fn bank_unit_count(&mut self, xd: &Xd) -> Result<()> {
        if !self.h.seq.enable_refmvbank || self.tree_type == CHROMA_PART {
            return Ok(());
        }
        let sb = self.mib_size;
        let sb_log2 = sb.trailing_zeros() as usize;
        let (row_in, col_in) = (xd.mi_row % sb, xd.mi_col % sb);
        let unit_log2 = sb_log2 - SB_TO_RMB_UNITS_LOG2;
        let unit = 1usize << unit_log2;
        let b = self.grid.mi(xd.cur)?.sb_type[0];
        let units = ((t(&MI_SIZE_WIDE, b)? >> unit_log2).max(1) * (t(&MI_SIZE_HIGH, b)? >> unit_log2).max(1)) as i32;
        let bank = &mut self.mv_bank;
        if row_in == 0 && col_in == 0 {
            bank.remain_hits = units.max(BANK_1ST_UNIT_UPDATE_COUNT);
            bank.unit_hits = 0;
        } else if row_in % unit == 0 && col_in % unit == 0 {
            bank.remain_hits += units;
            bank.unit_hits = 0;
        }
        Ok(())
    }

    /// av2_read_mode_info's bank step for an intra frame: an intrabc block's
    /// vector goes in (update_ref_mv_bank from within the superblock), any
    /// other block only counts toward the update budget.
    pub(crate) fn update_mv_bank(&mut self, xd: &Xd) -> Result<()> {
        if !self.h.seq.enable_refmvbank {
            return Ok(());
        }
        let m = self.grid.mi(xd.cur)?;
        let (intrabc, mv) = (m.is_intrabc(self.tree_type), m.mv);
        self.bank_unit_count(xd)?;
        if !intrabc {
            return Ok(());
        }
        let bank = &mut self.mv_bank;
        if bank.remain_hits == 0 || bank.unit_hits >= BANK_UNIT_MAX_LEFTOVER || bank.sb_hits >= MAX_RMB_SB_HITS as i32 {
            return Ok(());
        }
        bank.remain_hits -= 1;
        bank.unit_hits += 1;
        bank.sb_hits += 1;
        let (start, count) = (*bank.start.at(OTHERS)?, *bank.count.at(OTHERS)?);
        let mut found = None;
        for i in 0..count {
            let idx = (start + i) % REF_MV_BANK_SIZE;
            if *bank.ref_frame.at(idx)? == INTRA_FRAME && *bank.buf.at(OTHERS)?.at(idx)? == mv {
                found = Some(i);
                break;
            }
        }
        if let Some(f) = found {
            // Move it to the end.
            let idx = (start + f) % REF_MV_BANK_SIZE;
            let cand = *bank.buf.at(OTHERS)?.at(idx)?;
            for i in f..count.saturating_sub(1) {
                let (i0, i1) = ((start + i) % REF_MV_BANK_SIZE, (start + i + 1) % REF_MV_BANK_SIZE);
                let v = *bank.buf.at(OTHERS)?.at(i1)?;
                *bank.buf.at_mut(OTHERS)?.at_mut(i0)? = v;
                let rf = *bank.ref_frame.at(i1)?;
                *bank.ref_frame.at_mut(i0)? = rf;
            }
            let tail = (start + count - 1) % REF_MV_BANK_SIZE;
            *bank.buf.at_mut(OTHERS)?.at_mut(tail)? = cand;
            *bank.ref_frame.at_mut(tail)? = INTRA_FRAME;
            return Ok(());
        }
        let idx = (start + count) % REF_MV_BANK_SIZE;
        *bank.buf.at_mut(OTHERS)?.at_mut(idx)? = mv;
        *bank.ref_frame.at_mut(idx)? = INTRA_FRAME;
        if count < REF_MV_BANK_SIZE {
            *bank.count.at_mut(OTHERS)? += 1;
        } else {
            *bank.start.at_mut(OTHERS)? += 1;
        }
        Ok(())
    }
}

/// blk_size_log2_bawp and log_to_blk_size (static in reconinter.c): a side
/// of 0..=16 samples rounded down to 0, 4, 8 or 16 (under 3 counts as none).
const BAWP_LOG2: [usize; 17] = [0, 0, 0, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4];
const BAWP_SIZE: [usize; 5] = [0, 2, 4, 8, 16];
/// BAWP_MAX_REF_NUMB.
const BAWP_MAX: usize = 16;

/// derive_number_ref_samples_bawp: how many samples to take above and left.
fn bawp_counts(above: bool, left: bool, w: usize, h: usize) -> (usize, usize) {
    let (above, left) = (above && w > 0, left && h > 0);
    match (above, left) {
        (true, true) => {
            if w == 16 && h == 16 {
                (16, 16)
            } else if w > 4 && h > 4 {
                (8, 8)
            } else if w < 16 && h < 16 {
                (4, 4)
            } else if w == 16 {
                (16, 0)
            } else {
                (0, 16)
            }
        }
        (true, false) => (w, 0),
        (false, true) => (0, h),
        _ => (0, 0),
    }
}

impl FrameParse<'_, '_> {
    /// av2_build_morph_pred: an intrabc block's luma prediction rescaled by
    /// alpha and beta, fitted (derive_bawp_parameters) between the line
    /// above and the column left of the block and those of its reference.
    pub(crate) fn morph(&mut self, xd: &Xd, bsize: usize) -> Result<()> {
        let m = self.grid.mi(xd.cur)?;
        let (dr, dc) = (m.mv.0 >> 3, m.mv.1 >> 3);
        let (cx, cy) = (xd.mi_col * MI_SIZE, xd.mi_row * MI_SIZE);
        let fw = (self.h.frame.width as usize + 7) & !7;
        let fh = (self.h.frame.height as usize + 7) & !7;
        if cx >= fw || cy >= fh {
            return Ok(());
        }
        let (bw, bh) = (t(&BLOCK_SIZE_WIDE, bsize)?, t(&BLOCK_SIZE_HIGH, bsize)?);
        let ref_w = if cx + bw >= fw { fw - cx } else { bw };
        let ref_h = if cy + bh >= fh { fh - cy } else { bh };
        let (rx, ry) = (cx as i64 + i64::from(dc), cy as i64 + i64::from(dr));
        let p = self.frame.plane(0)?;
        let px = |x: i64, y: i64| -> Result<i32> {
            match (usize::try_from(x), usize::try_from(y)) {
                (Ok(x), Ok(y)) => Ok(i32::from(p.get(x, y)?)),
                _ => Err(Error::Invalid("morph reference outside the frame")),
            }
        };
        let (sw, sh) = (ref_w.min(BAWP_MAX), ref_h.min(BAWP_MAX));
        let width = *BAWP_SIZE.at(*BAWP_LOG2.at(sw)?)?;
        let height = *BAWP_SIZE.at(*BAWP_LOG2.at(sh)?)?;
        let (n_up, n_left) = bawp_counts(xd.up_available, xd.left_available, width, height);
        let (mut sx, mut sy, mut sxy, mut sxx, mut count) = (0i32, 0i32, 0i32, 0i32, 0i32);
        for (n, len, side, dir) in [(n_up, width, sw, 0), (n_left, height, sh, 1)] {
            if n == 0 {
                continue;
            }
            let mut refs = [0i32; BAWP_MAX];
            let mut recs = [0i32; BAWP_MAX];
            for i in 0..side {
                let (ox, oy) = if dir == 0 { (i as i64, -1) } else { (-1, i as i64) };
                *refs.at_mut(i)? = px(rx + ox, ry + oy)?;
                *recs.at_mut(i)? = px(cx as i64 + ox, cy as i64 + oy)?;
            }
            for i in 0..len.saturating_sub(side) {
                *refs.at_mut(i + side)? = *refs.at(i)?;
                *recs.at_mut(i + side)? = *recs.at(i)?;
            }
            let step = len / n;
            let start = if step == 1 { 0 } else { step >> 1 };
            for i in (start..len).step_by(step.max(1)) {
                let (a, b) = (*refs.at(i)?, *recs.at(i)?);
                sx += a;
                sy += b;
                sxy += a * b;
                sxx += a * a;
            }
            count += n as i32;
        }
        const SHIFT: i32 = 8;
        let (alpha, beta) = if count > 0 {
            let a = crate::cfl::linear_alpha(sx, sy, sxx, sxy, count, SHIFT)?;
            let a = if a == 0 { 1 << SHIFT } else { a };
            // derive_linear_parameters_beta, C division.
            (a, ((sy << SHIFT) - sx * a) / count)
        } else {
            (1 << SHIFT, -(1 << (SHIFT - 1)))
        };
        let max = (1i32 << self.h.seq.bit_depth) - 1;
        let p = self.frame.plane_mut(0)?;
        for j in 0..bh {
            for i in 0..bw {
                let v = i32::from(p.get(cx + i, cy + j)?);
                p.set(cx + i, cy + j, ((v * alpha + beta) >> SHIFT).clamp(0, max) as u16)?;
            }
        }
        Ok(())
    }
}
