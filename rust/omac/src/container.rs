//! The metadata area as raw chunks (spec 3.5): padding, and replacing the
//! tags of an existing entry, in place when the padding allows.

use crate::format::*;
use crate::Error;

pub const CHUNK_TAGS: &[u8; 4] = b"TAGS";
pub const CHUNK_MD5: &[u8; 4] = b"MD5 ";
pub const CHUNK_PAD: &[u8; 4] = b"PAD ";

/// The chunks of a metadata area, as `(type, body)`.
pub fn chunks(mut area: &[u8]) -> Result<Vec<([u8; 4], &[u8])>, Error> {
    let bad = || Error::Corrupt("malformed metadata");
    let mut out = Vec::new();
    while !area.is_empty() {
        if area.len() < 8 {
            return Err(bad());
        }
        let len = u32::from_le_bytes(area[4..8].try_into().unwrap()) as usize;
        let body = area.get(8..8usize.checked_add(len).ok_or_else(bad)?).ok_or_else(bad)?;
        out.push((area[..4].try_into().unwrap(), body));
        area = &area[8 + len..];
    }
    Ok(out)
}

/// Append a `PAD ` chunk that makes the area `total` bytes longer. A chunk
/// cannot be shorter than its 8-byte head, so 1..=7 are rounded up to 8.
pub fn push_padding(area: &mut Vec<u8>, total: usize) {
    if total == 0 {
        return;
    }
    let body = total.max(8) - 8;
    area.extend_from_slice(CHUNK_PAD);
    area.extend_from_slice(&(body as u32).to_le_bytes());
    area.resize(area.len() + body, 0);
}

/// Where the metadata area of an entry is: `[lo, hi)`.
fn area_of(data: &[u8]) -> Result<(StreamInfo, usize, usize), Error> {
    let h = Header::parse(data)?; // validates CRCs and structure
    if h.info.is_stream() {
        let (lo, hi) = crate::stream::head_area(data)?;
        Ok((StreamInfo::parse(data)?, lo, hi))
    } else {
        Ok((h.info, h.info.header_size(), h.block_offsets[0] as usize))
    }
}

/// The result of `retag`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Retagged {
    /// The new tags fit in the space the old tags and the padding had. The
    /// entry is unchanged except for its first `prefix.len()` bytes, which
    /// become `prefix`.
    InPlace { prefix: Vec<u8> },
    /// They did not fit: the whole entry, rewritten. Its padding is kept at
    /// the size it had, so that the next edit can be in place.
    Rewritten(Vec<u8>),
}

/// Replace the tags of an entry. Everything else in the entry (audio, MD5,
/// chunks of unknown type) is kept as it is.
pub fn retag(data: &[u8], tags: &[(String, String)]) -> Result<Retagged, Error> {
    let (info, lo, hi) = area_of(data)?;
    if info.version == VERSION_V1 {
        return Err(Error::Invalid("version 1 entries carry no tags".into()));
    }
    let old = chunks(&data[lo..hi])?;
    let mut area = write_metadata(tags, None)?;
    let mut pad = 0;
    for (kind, body) in &old {
        match kind {
            k if k == CHUNK_TAGS => {}
            k if k == CHUNK_PAD => pad += 8 + body.len(),
            _ => {
                area.extend_from_slice(kind);
                area.extend_from_slice(&(body.len() as u32).to_le_bytes());
                area.extend_from_slice(body);
            }
        }
    }
    let room = hi - lo;
    let spare = room as i64 - area.len() as i64;
    if spare == 0 || spare >= 8 {
        push_padding(&mut area, spare as usize);
        let mut prefix = data[..lo].to_vec();
        prefix.extend_from_slice(&area);
        debug_assert_eq!(prefix.len(), hi);
        let crc = header_crc(&prefix[..FIXED_HEADER_SIZE], &prefix[FIXED_HEADER_SIZE..]);
        prefix[32..36].copy_from_slice(&crc.to_le_bytes());
        return Ok(Retagged::InPlace { prefix });
    }
    // Rewrite: the area changes size, so every offset after it moves.
    push_padding(&mut area, pad);
    if area.len() as u64 > MAX_METADATA {
        return Err(Error::Invalid("metadata larger than 64 MiB".into()));
    }
    let delta = area.len() as i64 - room as i64;
    let mut out = Vec::with_capacity((data.len() as i64 + delta) as usize);
    out.extend_from_slice(&data[..lo]);
    out.extend_from_slice(&area);
    out.extend_from_slice(&data[hi..]);
    if info.is_stream() {
        out[FIXED_HEADER_SIZE..FIXED_HEADER_SIZE + 4].copy_from_slice(&(area.len() as u32).to_le_bytes());
        crate::stream::shift_trailer(&mut out, delta)?;
    } else {
        let io = info.index_offset();
        for k in 0..=info.num_blocks as usize {
            let at = io + 8 * k;
            let v = u64::from_le_bytes(out[at..at + 8].try_into().unwrap());
            out[at..at + 8].copy_from_slice(&((v as i64 + delta) as u64).to_le_bytes());
        }
    }
    let end = lo + area.len();
    let crc = header_crc(&out[..FIXED_HEADER_SIZE], &out[FIXED_HEADER_SIZE..end]);
    out[32..36].copy_from_slice(&crc.to_le_bytes());
    Ok(Retagged::Rewritten(out))
}

/// Recompute every checksum of an entry from its current bytes: the header
/// CRC, block CRCs, and in the stream layout the frame checks and the
/// trailer CRC. For tests and fuzzing, which need damaged entries whose
/// checksums nevertheless hold; it never panics on malformed input.
#[doc(hidden)]
pub fn fix_crcs(d: &mut [u8]) {
    let Ok(info) = StreamInfo::parse(d) else { return };
    if info.is_stream() {
        crate::stream::fix_crcs(d);
        return;
    }
    let hs = info.header_size();
    if d.len() < hs {
        return;
    }
    let io = info.index_offset();
    let at = |d: &[u8], j: usize| u64::from_le_bytes(d[io + 8 * j..io + 8 * j + 8].try_into().unwrap()) as usize;
    let first = at(d, 0);
    let end = if first >= hs && first <= d.len() { first } else { hs };
    let crc = header_crc(&d[..FIXED_HEADER_SIZE], &d[FIXED_HEADER_SIZE..end]);
    d[32..36].copy_from_slice(&crc.to_le_bytes());
    for k in 0..info.num_blocks as usize {
        let (a, z) = (at(d, k), at(d, k + 1));
        if a.checked_add(4).is_some_and(|a4| a4 <= z) && z <= d.len() {
            let c = crc32c::crc32c(&d[a + 4..z]);
            d[a..a + 4].copy_from_slice(&c.to_le_bytes());
        }
    }
}
