//! Reconstruction, stage by stage, inline with the parse as AVM's decoder
//! does it (parse_decode_block): each transform block is predicted, then its
//! residual added, before the next is read.
//!
//! Checked so far: every transform block's dequantized coefficients, as AVM
//! hands them to its inverse transform (`av2-check --dequant`); each block's
//! residual ([`crate::itx::residual`]) as AVM's prediction plus the residual
//! against AVM's reconstruction (`av2-check --recon`); and each prediction
//! against AVM's, fed AVM's own neighbours (`av2-check --intra`, through the
//! [`Hook`] below), or with `--no-feed` the whole frame from av2-tone's own.

use crate::blk::At;
use crate::error::{Error, Result};

/// One transform block, as the inverse transform will receive it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxBlock {
    pub plane: u8,
    /// The block's top-left in its plane, in samples.
    pub x: u32,
    pub y: u32,
    /// A TX_SIZE and a TX_TYPE (secondary-transform bits included).
    pub tx_size: u8,
    pub tx_type: u16,
    /// The eob AVM passes on: for chroma under CCTX, the larger of U's and V's.
    pub eob: u16,
    /// Dequantized, after CCTX, at each coefficient's position in the
    /// adjusted transform size (64-point sides keep their first 32).
    pub coeffs: Vec<i32>,
    /// get_intra_mode for the block's plane: its prediction mode (a chroma
    /// mode mapped to luma's), or the wide-angle mode it maps to for this
    /// transform's shape. The secondary transform reads it.
    pub mode: u8,
    /// is_inter_block, which on a key frame means intra block copy.
    pub inter: bool,
}

/// One plane of the frame being reconstructed, padded out to whole 128x128
/// superblocks (in luma) so that a transform block hanging over the frame's
/// edge, as AVM's are allowed to, still lands inside it.
#[derive(Debug, Clone)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u16>,
}

impl Plane {
    fn new(width: usize, height: usize) -> Plane {
        Plane { width, height, data: vec![0; width * height] }
    }
    fn index(&self, x: usize, y: usize) -> Result<usize> {
        if x < self.width && y < self.height { Ok(y * self.width + x) } else { Err(Error::Invalid("sample position")) }
    }
    pub fn get(&self, x: usize, y: usize) -> Result<u16> {
        Ok(*self.data.at(self.index(x, y)?)?)
    }
    pub fn set(&mut self, x: usize, y: usize, v: u16) -> Result<()> {
        let i = self.index(x, y)?;
        *self.data.at_mut(i)? = v;
        Ok(())
    }
    /// A w x h block of samples at (x, y), row by row.
    pub fn block(&self, x: usize, y: usize, w: usize, h: usize) -> Result<Vec<u16>> {
        let mut out = Vec::with_capacity(w * h);
        for r in 0..h {
            let i = self.index(x, y + r)?;
            let row = self.data.get(i..i + w).ok_or(Error::Invalid("block outside its plane"))?;
            out.extend_from_slice(row);
        }
        Ok(out)
    }
    /// Writes a w x h block of samples at (x, y).
    pub fn put_block(&mut self, x: usize, y: usize, w: usize, h: usize, samples: &[u16]) -> Result<()> {
        for r in 0..h {
            let i = self.index(x, y + r)?;
            let src = samples.get(r * w..r * w + w).ok_or(Error::Invalid("block sample count"))?;
            self.data.get_mut(i..i + w).ok_or(Error::Invalid("block outside its plane"))?.copy_from_slice(src);
        }
        Ok(())
    }
}

/// The frame being reconstructed: before any loop filter, what AVM's
/// decoder holds once every tile is decoded.
#[derive(Debug, Clone)]
pub struct Frame {
    pub planes: Vec<Plane>,
    pub bit_depth: u32,
}

impl Frame {
    pub(crate) fn new(h: &crate::Headers) -> Frame {
        let s = &h.seq;
        let align = |n: u32| (n as usize).div_ceil(128) * 128;
        let (w, ht) = (align(h.frame.mi_cols * 4), align(h.frame.mi_rows * 4));
        let mut planes = vec![Plane::new(w, ht)];
        if !s.monochrome {
            let (sx, sy) = (s.subsampling_x, s.subsampling_y);
            planes.push(Plane::new(w >> sx, ht >> sy));
            planes.push(Plane::new(w >> sx, ht >> sy));
        }
        Frame { planes, bit_depth: s.bit_depth }
    }
    pub fn plane(&self, p: usize) -> Result<&Plane> {
        self.planes.get(p).ok_or(Error::Invalid("plane"))
    }
    pub fn plane_mut(&mut self, p: usize) -> Result<&mut Plane> {
        self.planes.get_mut(p).ok_or(Error::Invalid("plane"))
    }
}

/// A reconstruction step, in AVM's decode order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// av2_predict_intra_block_facade: one transform block's intra
    /// prediction.
    Intra,
    /// av2_build_inter_predictors: an intra-block-copy block's prediction,
    /// one plane.
    Inter,
    /// av2_build_morph_pred: an intra-block-copy block's luma, rescaled.
    Morph,
    /// The residual added to a transform block (the destination after
    /// av2_inverse_transform_block).
    Residual,
    /// av2_loop_filter_frame: one whole plane, deblocked (8-aligned).
    Deblock,
    /// av2_cdef_frame: one whole plane after CDEF (8-aligned).
    Cdef,
    /// ccso_frame: one whole plane after CCSO (8-aligned).
    Ccso,
    /// gdf_filter_frame: one whole plane after GDF (8-aligned).
    Gdf,
}

/// What the decoder just wrote into the frame.
#[derive(Debug, Clone, Copy)]
pub struct Event {
    pub step: Step,
    pub plane: u8,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    /// Which predictor wrote it, for tallies: "dc", "directional", "cfl"...
    pub what: &'static str,
    /// False when av2-tone has no implementation of this predictor yet and
    /// left the block as it was.
    pub built: bool,
}

/// Called after every step with the frame as the decoder left it. A checker
/// can compare the block against another decoder's and overwrite it, so that
/// every later step starts from the other decoder's samples.
pub type Hook<'a> = dyn FnMut(&Event, &mut Frame) -> Result<()> + 'a;

/// The transform blocks of the key frame in an OBU stream, in decode order.
pub fn transform_blocks(stream: &[u8]) -> Result<(crate::Headers, Vec<TxBlock>)> {
    let (headers, blocks, _) = reconstruct(stream, None)?;
    Ok((headers, blocks))
}

/// Decodes the key frame through deblocking, CDEF and CCSO, calling `hook` after
/// every prediction, every residual and each filtered plane.
pub fn reconstruct(stream: &[u8], hook: Option<&mut Hook<'_>>) -> Result<(crate::Headers, Vec<TxBlock>, Frame)> {
    let (headers, group) = crate::parse_obus(stream)?;
    // Shortens the closure's lifetime to the borrow's, which Option<&mut>
    // won't do by itself.
    let hook = hook.map(|h| -> &mut Hook<'_> { h });
    let (blocks, frame) = crate::parse::parse_tiles(&headers, group.data, None, hook)?;
    Ok((headers, blocks, frame))
}
