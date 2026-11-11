//! `omac`: encode, decode, verify, inspect, tag, convert and recover `.omac` files.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::process::ExitCode;

use omac::format::FORMAT_INT;
use omac::{EncoderConfig, Extras, Header, Retagged, StreamDecoder, StreamEncoder};

const USAGE: &str = "\
omac: lossless audio, any number of channels

usage:
  omac encode  IN [-o OUT.omac]   IN is .wav or .flac, or - for WAV on stdin
  omac decode  IN [-o OUT.wav]    OUT - writes WAV to stdout; IN - reads a stream from stdin
  omac verify  FILE...            decode everything, check CRCs and the MD5
  omac info    FILE...            header fields and tags
  omac tag     FILE [--set KEY=VALUE]... [--remove KEY]... [--clear]
  omac convert IN -o OUT [--stream | --indexed]   change layout without recoding
  omac recover IN -o OUT          salvage a cut or damaged stream

encode options:
  -l, --level N       0 (fastest) to 8 (smallest); default 5
  -b, --block N       frames per block; default 4096 below 32 kHz, 8192 above
  -j, --threads N     encoder threads; default 1
      --ref-depth N   inter-channel prediction chain; 0 = independent channels; default 1
      --no-md5        do not store an MD5 of the audio
      --tag KEY=VALUE add a tag (repeatable); FLAC tags are copied
      --padding N     bytes reserved for later tag edits; default 4096
      --stream        write the stream layout (always used when IN or OUT is -)
  -f, --force         overwrite OUT
";

type Res<T> = Result<T, String>;

fn fail<T>(m: impl Into<String>) -> Res<T> {
    Err(m.into())
}

fn io_err(what: &str) -> impl Fn(io::Error) -> String + '_ {
    move |e| format!("{what}: {e}")
}

fn codec(e: omac::Error) -> String {
    e.to_string()
}

// --------------------------------------------------------------------------
// Arguments
// --------------------------------------------------------------------------

#[derive(Default)]
struct Args {
    files: Vec<String>,
    out: Option<String>,
    level: Option<u8>,
    block: Option<u32>,
    threads: Option<usize>,
    ref_depth: Option<u8>,
    no_md5: bool,
    tags: Vec<(String, String)>,
    remove: Vec<String>,
    clear: bool,
    padding: Option<u32>,
    stream: bool,
    indexed: bool,
    force: bool,
}

fn key_value(s: &str) -> Res<(String, String)> {
    match s.split_once('=') {
        Some((k, v)) if !k.is_empty() => Ok((k.to_string(), v.to_string())),
        _ => fail(format!("expected KEY=VALUE, got {s:?}")),
    }
}

fn parse_args(argv: &[String]) -> Res<Args> {
    let mut a = Args::default();
    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        fn num<T: std::str::FromStr>(name: &str, v: String) -> Res<T> {
            v.parse().map_err(|_| format!("{name}: {v:?} is not a valid number"))
        }
        match arg.as_str() {
            "-o" | "--output" => a.out = Some(value(arg)?),
            "-l" | "--level" => a.level = Some(num(arg, value(arg)?)?),
            "-b" | "--block" => a.block = Some(num(arg, value(arg)?)?),
            "-j" | "--threads" => a.threads = Some(num(arg, value(arg)?)?),
            "--ref-depth" => a.ref_depth = Some(num(arg, value(arg)?)?),
            "--padding" => a.padding = Some(num(arg, value(arg)?)?),
            "--no-md5" => a.no_md5 = true,
            "--tag" | "--set" => a.tags.push(key_value(&value(arg)?)?),
            "--remove" => a.remove.push(value(arg)?),
            "--clear" => a.clear = true,
            "--stream" => a.stream = true,
            "--indexed" => a.indexed = true,
            "-f" | "--force" => a.force = true,
            "-" => a.files.push(arg.clone()),
            s if s.starts_with('-') => return fail(format!("unknown option {s}")),
            _ => a.files.push(arg.clone()),
        }
    }
    Ok(a)
}

fn config(a: &Args, sample_rate: u32) -> EncoderConfig {
    EncoderConfig {
        block_size: a.block.unwrap_or(if sample_rate < 32000 { 4096 } else { 8192 }),
        level: a.level.unwrap_or(5),
        threads: a.threads.unwrap_or(1),
        ref_depth: a.ref_depth.unwrap_or(1),
        md5: !a.no_md5,
    }
}

fn create(path: &str, force: bool) -> Res<File> {
    if !force && std::path::Path::new(path).exists() {
        return fail(format!("{path} exists; use -f to overwrite"));
    }
    File::create(path).map_err(io_err(path))
}

fn replace_ext(path: &str, ext: &str) -> String {
    std::path::Path::new(path).with_extension(ext).to_string_lossy().into_owned()
}

// --------------------------------------------------------------------------
// WAV
// --------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct WavFormat {
    channels: usize,
    sample_rate: u32,
    /// Bits a sample occupies in the file: 8, 16, 24 or 32.
    bits: u32,
    float: bool,
}

/// Read chunks up to the start of the samples; returns the format and the
/// data size the header claims (None when unknown: a WAV written to a pipe).
fn wav_header(r: &mut impl Read) -> Res<(WavFormat, Option<u64>)> {
    let mut b = [0u8; 12];
    r.read_exact(&mut b).map_err(io_err("WAV header"))?;
    let rf64 = &b[..4] == b"RF64";
    if (&b[..4] != b"RIFF" && !rf64) || &b[8..] != b"WAVE" {
        return fail("not a WAV file");
    }
    let mut fmt = None;
    let mut ds64 = None;
    loop {
        let mut h = [0u8; 8];
        r.read_exact(&mut h).map_err(|_| "WAV file has no data chunk".to_string())?;
        let size = u32::from_le_bytes(h[4..].try_into().unwrap());
        match &h[..4] {
            b"data" => {
                let f = fmt.ok_or("WAV data chunk precedes its fmt chunk")?;
                let n = match (size, ds64) {
                    (0xffff_ffff, Some(n)) => Some(n),
                    (0xffff_ffff, None) | (0, _) => None,
                    (n, _) => Some(n as u64),
                };
                return Ok((f, n));
            }
            id => {
                let mut body = vec![0u8; size as usize + (size & 1) as usize];
                r.read_exact(&mut body).map_err(io_err("WAV chunk"))?;
                if id == b"ds64" && body.len() >= 16 {
                    ds64 = Some(u64::from_le_bytes(body[8..16].try_into().unwrap()));
                }
                if id == b"fmt " {
                    if body.len() < 16 {
                        return fail("WAV fmt chunk is too short");
                    }
                    let mut tag = u16::from_le_bytes([body[0], body[1]]);
                    if tag == 0xfffe && body.len() >= 26 {
                        tag = u16::from_le_bytes([body[24], body[25]]); // sub-format
                    }
                    let f = WavFormat {
                        channels: u16::from_le_bytes([body[2], body[3]]) as usize,
                        sample_rate: u32::from_le_bytes(body[4..8].try_into().unwrap()),
                        bits: u16::from_le_bytes([body[14], body[15]]) as u32,
                        float: tag == 3,
                    };
                    let ok = match tag {
                        1 => matches!(f.bits, 8 | 16 | 24 | 32),
                        3 => f.bits == 32,
                        _ => false,
                    };
                    if !ok || f.channels == 0 {
                        return fail(format!(
                            "unsupported WAV format (tag {tag}, {} bits): OMAC stores integer PCM and 32-bit float",
                            f.bits
                        ));
                    }
                    fmt = Some(f);
                }
            }
        }
    }
}

/// Samples of `bytes` (a whole number of frames) as the coded integers, or
/// as floats for a float file.
fn wav_samples(f: &WavFormat, bytes: &[u8], ints: &mut Vec<i32>, floats: &mut Vec<f32>) {
    ints.clear();
    floats.clear();
    match (f.float, f.bits) {
        (true, _) => floats.extend(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()))),
        (_, 8) => ints.extend(bytes.iter().map(|&b| b as i32 - 128)),
        (_, 16) => ints.extend(bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as i32)),
        (_, 24) => ints.extend(bytes.chunks_exact(3).map(|b| i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8)),
        _ => ints.extend(bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()))),
    }
}

/// A WAV header for `frames` frames (None: unknown, for a pipe).
fn wav_head(info: &omac::StreamInfo, frames: Option<u64>) -> Vec<u8> {
    let float = info.sample_format != FORMAT_INT;
    let bytes = if float { 4 } else { info.bits_per_sample.div_ceil(8) };
    let c = info.channels;
    let data = frames.map(|n| n * c as u64 * bytes as u64);
    let extensible = c > 2 || (!float && info.bits_per_sample != bytes * 8) || bytes > 2;
    let fmt_len: u32 = if extensible { 40 } else { 16 };
    let small = |n: Option<u64>, extra: u64| n.and_then(|n| u32::try_from(n + extra).ok()).unwrap_or(0xffff_ffff);
    let mut h = Vec::new();
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&small(data, 20 + fmt_len as u64).to_le_bytes());
    h.extend_from_slice(b"WAVEfmt ");
    h.extend_from_slice(&fmt_len.to_le_bytes());
    let tag: u16 = if float { 3 } else { 1 };
    h.extend_from_slice(&(if extensible { 0xfffe } else { tag }).to_le_bytes());
    h.extend_from_slice(&(c as u16).to_le_bytes());
    h.extend_from_slice(&info.sample_rate.to_le_bytes());
    h.extend_from_slice(&info.sample_rate.saturating_mul(c * bytes).to_le_bytes());
    h.extend_from_slice(&((c * bytes) as u16).to_le_bytes());
    h.extend_from_slice(&((bytes * 8) as u16).to_le_bytes());
    if extensible {
        h.extend_from_slice(&22u16.to_le_bytes());
        let valid = if float { 32 } else { info.bits_per_sample };
        h.extend_from_slice(&(valid as u16).to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes()); // channel mask: unspecified
        h.extend_from_slice(&tag.to_le_bytes());
        h.extend_from_slice(&[0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
    }
    h.extend_from_slice(b"data");
    h.extend_from_slice(&small(data, 0).to_le_bytes());
    h
}

/// Write coded integers as WAV sample bytes.
fn wav_write(info: &omac::StreamInfo, ints: &[i32], w: &mut impl Write) -> io::Result<()> {
    let mut buf = Vec::with_capacity(ints.len().min(1 << 16) * 4);
    for chunk in ints.chunks(1 << 16) {
        buf.clear();
        if info.sample_format != FORMAT_INT {
            let mut f = vec![0f32; chunk.len()];
            omac::samples_to_f32(info, chunk, &mut f);
            f.iter().for_each(|v| buf.extend_from_slice(&v.to_le_bytes()));
        } else {
            match info.bits_per_sample.div_ceil(8) {
                1 => buf.extend(chunk.iter().map(|&v| (v + 128) as u8)),
                2 => chunk.iter().for_each(|&v| buf.extend_from_slice(&(v as i16).to_le_bytes())),
                3 => chunk.iter().for_each(|&v| buf.extend_from_slice(&v.to_le_bytes()[..3])),
                _ => chunk.iter().for_each(|&v| buf.extend_from_slice(&v.to_le_bytes())),
            }
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

// --------------------------------------------------------------------------
// encode
// --------------------------------------------------------------------------

/// Everything a FLAC file holds that an entry keeps.
struct Flac {
    samples: Vec<i32>,
    channels: usize,
    sample_rate: u32,
    bits: u32,
    tags: Vec<(String, String)>,
    md5: Option<[u8; 16]>,
}

fn read_flac(path: &str) -> Res<Flac> {
    let bad = |e: claxon::Error| format!("{path}: {e}");
    let mut r = claxon::FlacReader::open(path).map_err(bad)?;
    let si = r.streaminfo();
    let c = si.channels as usize;
    let tags = r.tags().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let mut samples = Vec::with_capacity(si.samples.unwrap_or(0) as usize * c);
    let mut blocks = r.blocks();
    let mut buf = Vec::new();
    while let Some(block) = blocks.read_next_or_eof(buf).map_err(bad)? {
        let n = block.duration() as usize;
        let at = samples.len();
        samples.resize(at + n * c, 0);
        for ch in 0..c {
            for (dst, &v) in samples[at + ch..].iter_mut().step_by(c).zip(block.channel(ch as u32)) {
                *dst = v;
            }
        }
        buf = block.into_buffer();
    }
    // An all-zero MD5 means the FLAC encoder did not compute one.
    let md5 = (si.md5sum != [0u8; 16]).then_some(si.md5sum);
    Ok(Flac { samples, channels: c, sample_rate: si.sample_rate, bits: si.bits_per_sample, tags, md5 })
}

fn encode(a: &Args) -> Res<()> {
    let [input] = &a.files[..] else { return fail("encode takes one input file") };
    let stdin = input == "-";
    let out_path = match (&a.out, stdin) {
        (Some(o), _) => o.clone(),
        (None, true) => "-".to_string(),
        (None, false) => replace_ext(input, "omac"),
    };
    let padding = a.padding.unwrap_or(4096);
    if stdin || out_path == "-" || a.stream {
        if input.to_ascii_lowercase().ends_with(".flac") {
            return fail("--stream takes WAV input; encode the FLAC file, then `omac convert --stream`");
        }
        return encode_stream(a, input, &out_path, padding);
    }

    let entry = if input.to_ascii_lowercase().ends_with(".flac") {
        let f = read_flac(input)?;
        let cfg = config(a, f.sample_rate);
        // The MD5 is computed from the samples just decoded. If the FLAC
        // file carries one, the two must agree, or the decode was wrong.
        let md5 = cfg.md5.then(|| omac::md5::of_samples(&f.samples, f.bits));
        if let (Some(ours), Some(theirs)) = (md5, f.md5) {
            if ours != theirs {
                return fail(format!("{input}: decoded audio does not match the MD5 in the FLAC file"));
            }
        }
        let mut tags = f.tags;
        tags.extend(a.tags.iter().cloned());
        let extras = Extras { tags: &tags, md5, padding, ..Default::default() };
        omac::encode_with(&f.samples, f.channels, f.sample_rate, f.bits, None, &cfg, &extras).map_err(codec)?
    } else {
        let mut r = BufReader::new(File::open(input).map_err(io_err(input))?);
        let (f, size) = wav_header(&mut r)?;
        let mut bytes = Vec::new();
        match size {
            Some(n) => {
                r.take(n).read_to_end(&mut bytes).map_err(io_err(input))?;
            }
            None => {
                r.read_to_end(&mut bytes).map_err(io_err(input))?;
            }
        }
        let frame = f.channels * (f.bits as usize / 8);
        bytes.truncate(bytes.len() / frame * frame);
        let (mut ints, mut floats) = (Vec::new(), Vec::new());
        wav_samples(&f, &bytes, &mut ints, &mut floats);
        drop(bytes);
        let cfg = config(a, f.sample_rate);
        if f.float {
            omac::encode_f32_with(&floats, f.channels, f.sample_rate, None, &cfg, &a.tags, padding).map_err(codec)?
        } else {
            let extras = Extras { tags: &a.tags, padding, ..Default::default() };
            omac::encode_with(&ints, f.channels, f.sample_rate, f.bits, None, &cfg, &extras).map_err(codec)?
        }
    };
    create(&out_path, a.force)?.write_all(&entry).map_err(io_err(&out_path))
}

/// WAV in, stream layout out, in bounded memory.
fn encode_stream(a: &Args, input: &str, out_path: &str, padding: u32) -> Res<()> {
    let mut r: Box<dyn Read> = if input == "-" {
        Box::new(io::stdin().lock())
    } else {
        Box::new(BufReader::new(File::open(input).map_err(io_err(input))?))
    };
    let mut w: Box<dyn Write> = if out_path == "-" {
        Box::new(BufWriter::new(io::stdout().lock()))
    } else {
        Box::new(BufWriter::new(create(out_path, a.force)?))
    };
    let (f, size) = wav_header(&mut r)?;
    let cfg = config(a, f.sample_rate);
    let mut enc = if f.float {
        StreamEncoder::new_f32(f.channels, f.sample_rate, &cfg, &a.tags, padding)
    } else {
        StreamEncoder::new(f.channels, f.sample_rate, f.bits, &cfg, &a.tags, padding)
    }
    .map_err(codec)?;
    let werr = io_err(out_path);
    w.write_all(enc.head()).map_err(&werr)?;
    let frame = f.channels * (f.bits as usize / 8);
    let mut buf = vec![0u8; frame * 4096];
    let mut left = size.unwrap_or(u64::MAX);
    let (mut ints, mut floats) = (Vec::new(), Vec::new());
    let mut fill = 0;
    loop {
        let want = (buf.len() - fill).min(left.min(usize::MAX as u64) as usize);
        let n = if want == 0 { 0 } else { r.read(&mut buf[fill..fill + want]).map_err(io_err(input))? };
        fill += n;
        left -= n as u64;
        let whole = if n == 0 { fill / frame * frame } else if fill == buf.len() { fill } else { continue };
        wav_samples(&f, &buf[..whole], &mut ints, &mut floats);
        let out = if f.float { enc.push_f32(&floats) } else { enc.push(&ints) }.map_err(codec)?;
        w.write_all(&out).map_err(&werr)?;
        fill = 0;
        if n == 0 {
            break;
        }
    }
    w.write_all(&enc.finish().map_err(codec)?).map_err(&werr)?;
    w.flush().map_err(&werr)
}

// --------------------------------------------------------------------------
// decode, verify, info
// --------------------------------------------------------------------------

fn read_file(path: &str) -> Res<Vec<u8>> {
    std::fs::read(path).map_err(io_err(path))
}

fn decode(a: &Args) -> Res<()> {
    let [input] = &a.files[..] else { return fail("decode takes one input file") };
    let out_path = match (&a.out, input.as_str()) {
        (Some(o), _) => o.clone(),
        (None, "-") => "-".to_string(),
        (None, _) => replace_ext(input, "wav"),
    };
    let mut w: Box<dyn Write> = if out_path == "-" {
        Box::new(BufWriter::new(io::stdout().lock()))
    } else {
        Box::new(BufWriter::new(create(&out_path, a.force)?))
    };
    let werr = io_err(&out_path);
    if input == "-" {
        // A stream from a pipe: decoded as it arrives, length unknown.
        let mut dec = StreamDecoder::new();
        let mut r = io::stdin().lock();
        let mut buf = vec![0u8; 1 << 16];
        let mut started = false;
        loop {
            let n = r.read(&mut buf).map_err(io_err("stdin"))?;
            if n == 0 {
                break;
            }
            let samples = dec.push(&buf[..n]).map_err(codec)?;
            if let Some(info) = dec.info() {
                if !started {
                    w.write_all(&wav_head(info, None)).map_err(&werr)?;
                    started = true;
                }
                wav_write(info, &samples, &mut w).map_err(&werr)?;
            }
        }
        if !started {
            return fail("stdin: not an OMAC stream");
        }
        if dec.lost_blocks() > 0 {
            eprintln!("omac: {} damaged blocks were replaced by silence", dec.lost_blocks());
        }
        return w.flush().map_err(&werr);
    }
    let data = read_file(input)?;
    let (h, samples) = omac::decode_all(&data, true, a.threads.unwrap_or(1)).map_err(codec)?;
    w.write_all(&wav_head(&h.info, Some(h.info.num_frames))).map_err(&werr)?;
    wav_write(&h.info, &samples, &mut w).map_err(&werr)?;
    w.flush().map_err(&werr)
}

fn verify(a: &Args) -> Res<()> {
    if a.files.is_empty() {
        return fail("verify takes at least one file");
    }
    let mut bad = 0;
    for path in &a.files {
        match read_file(path).and_then(|d| omac::verify(&d, a.threads.unwrap_or(1)).map_err(codec)) {
            Ok(v) => println!(
                "{path}: ok ({} frames, {} channels, {})",
                v.frames,
                v.channels,
                if v.has_md5 { "MD5 matches" } else { "CRCs only: no MD5 stored" }
            ),
            Err(e) => {
                bad += 1;
                println!("{path}: FAILED: {e}");
            }
        }
    }
    if bad > 0 { fail(format!("{bad} of {} files failed", a.files.len())) } else { Ok(()) }
}

fn info(a: &Args) -> Res<()> {
    if a.files.is_empty() {
        return fail("info takes at least one file");
    }
    for path in &a.files {
        let data = read_file(path)?;
        let h = Header::parse(&data).map_err(|e| format!("{path}: {e}"))?;
        let i = &h.info;
        let secs = i.num_frames as f64 / i.sample_rate as f64;
        let pcm = i.num_frames as f64 * i.channels as f64 * (if i.sample_format == FORMAT_INT { i.bits_per_sample.div_ceil(8) } else { 4 }) as f64;
        println!("{path}");
        println!("  format      OMAC version {}, {} layout", i.version, if i.is_stream() { "stream" } else { "indexed" });
        println!(
            "  audio       {} Hz, {} channel{}, {}",
            i.sample_rate,
            i.channels,
            if i.channels == 1 { "" } else { "s" },
            if i.sample_format == FORMAT_INT { format!("{}-bit integer", i.bits_per_sample) } else { "32-bit float".to_string() }
        );
        println!("  length      {} frames ({:.3} s)", i.num_frames, secs);
        println!("  blocks      {} of {} frames", i.num_blocks, i.block_size);
        if pcm > 0.0 {
            println!("  size        {} bytes ({:.1}% of PCM)", data.len(), 100.0 * data.len() as f64 / pcm);
        }
        match h.md5 {
            Some(m) => println!("  md5         {}", m.iter().map(|b| format!("{b:02x}")).collect::<String>()),
            None => println!("  md5         none"),
        }
        if h.valid_frames.iter().any(|&v| v != i.num_frames) {
            println!("  valid       {:?}", h.valid_frames);
        }
        for (k, v) in &h.tags {
            println!("  tag         {k}={v}");
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------
// tag, convert, recover
// --------------------------------------------------------------------------

fn tag(a: &Args) -> Res<()> {
    let [path] = &a.files[..] else { return fail("tag takes one file") };
    let data = read_file(path)?;
    let h = Header::parse(&data).map_err(codec)?;
    if a.tags.is_empty() && a.remove.is_empty() && !a.clear {
        for (k, v) in &h.tags {
            println!("{k}={v}");
        }
        return Ok(());
    }
    let mut tags = if a.clear { Vec::new() } else { h.tags };
    tags.retain(|(k, _)| !a.remove.iter().any(|r| r.eq_ignore_ascii_case(k)));
    // --set replaces every value of its key.
    for (k, _) in &a.tags {
        tags.retain(|(old, _)| !old.eq_ignore_ascii_case(k));
    }
    tags.extend(a.tags.iter().cloned());
    match omac::retag(&data, &tags).map_err(codec)? {
        Retagged::InPlace { prefix } => {
            let mut f = std::fs::OpenOptions::new().write(true).open(path).map_err(io_err(path))?;
            f.seek(SeekFrom::Start(0)).map_err(io_err(path))?;
            f.write_all(&prefix).map_err(io_err(path))?;
            eprintln!("omac: tags updated in place ({} bytes written)", prefix.len());
        }
        Retagged::Rewritten(entry) => {
            // Through a temporary file, so that a failure leaves the original.
            let tmp = format!("{path}.tmp{}", std::process::id());
            std::fs::write(&tmp, &entry).map_err(io_err(&tmp))?;
            std::fs::rename(&tmp, path).map_err(io_err(path))?;
            eprintln!("omac: tags outgrew the padding; file rewritten");
        }
    }
    Ok(())
}

fn convert(a: &Args) -> Res<()> {
    let ([input], Some(out)) = (&a.files[..], &a.out) else { return fail("convert takes one input and -o OUT") };
    if a.stream == a.indexed {
        return fail("convert needs exactly one of --stream and --indexed");
    }
    let data = read_file(input)?;
    let h = Header::parse(&data).map_err(codec)?;
    let new = match (a.stream, h.info.is_stream()) {
        (true, false) => omac::to_stream(&data),
        (false, true) => omac::to_indexed(&data),
        _ => Ok(data),
    }
    .map_err(codec)?;
    create(out, a.force)?.write_all(&new).map_err(io_err(out))
}

fn recover(a: &Args) -> Res<()> {
    let ([input], Some(out)) = (&a.files[..], &a.out) else { return fail("recover takes one input and -o OUT") };
    let r = omac::recover(&read_file(input)?).map_err(codec)?;
    create(out, a.force)?.write_all(&r.entry).map_err(io_err(out))?;
    eprintln!(
        "omac: kept {} blocks, {} lost (silence){}",
        r.blocks,
        r.lost_blocks,
        if r.had_trailer { "" } else { "; the stream had no trailer (it was never finished)" }
    );
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first() else {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    let run = || -> Res<()> {
        let a = parse_args(&argv[1..])?;
        match cmd.as_str() {
            "encode" => encode(&a),
            "decode" => decode(&a),
            "verify" => verify(&a),
            "info" => info(&a),
            "tag" => tag(&a),
            "convert" => convert(&a),
            "recover" => recover(&a),
            "-h" | "--help" | "help" => {
                print!("{USAGE}");
                Ok(())
            }
            "-V" | "--version" => {
                println!("omac {}", env!("CARGO_PKG_VERSION"));
                Ok(())
            }
            other => fail(format!("unknown command {other:?}; see omac --help")),
        }
    };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("omac: {e}");
            ExitCode::FAILURE
        }
    }
}
