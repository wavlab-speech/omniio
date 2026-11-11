//! The `omac` command-line tool, end to end (needs `--features cli`).
#![cfg(feature = "cli")]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn omac() -> Command {
    Command::new(env!("CARGO_BIN_EXE_omac"))
}

fn run(args: &[&str]) -> (bool, String, String) {
    let o = omac().args(args).output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into(), String::from_utf8_lossy(&o.stderr).into())
}

fn ok(args: &[&str]) -> String {
    let (good, out, err) = run(args);
    assert!(good, "omac {args:?} failed: {err}");
    out + &err
}

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A plain WAV file: (tag 1 integer | 3 float), sample bytes as given.
fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&tag.to_le_bytes());
    w.extend_from_slice(&channels.to_le_bytes());
    w.extend_from_slice(&rate.to_le_bytes());
    w.extend_from_slice(&(rate * channels as u32 * bits as u32 / 8).to_le_bytes());
    w.extend_from_slice(&(channels * bits / 8).to_le_bytes());
    w.extend_from_slice(&bits.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    w.extend_from_slice(data);
    w
}

/// The sample bytes of a WAV file.
fn wav_data(w: &[u8]) -> &[u8] {
    let mut at = 12;
    loop {
        let size = u32::from_le_bytes(w[at + 4..at + 8].try_into().unwrap()) as usize;
        if &w[at..at + 4] == b"data" {
            return &w[at + 8..(at + 8 + size).min(w.len())];
        }
        at += 8 + size + (size & 1);
    }
}

/// Sample bytes of a wandering signal, `bytes` per sample.
fn samples(frames: usize, channels: usize, bytes: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut y = vec![0i64; channels];
    let top = 1i64 << (8 * bytes - 2);
    let mut out = Vec::new();
    for i in 0..frames * channels {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let c = i % channels;
        y[c] = (y[c] + (s % (top as u64 / 64)) as i64 - top / 128).clamp(-top, top - 1);
        let v = if bytes == 1 { y[c] + 128 } else { y[c] };
        out.extend_from_slice(&v.to_le_bytes()[..bytes]);
    }
    out
}

#[test]
fn wav_round_trips_for_every_sample_type() {
    let d = dir("cli_wav");
    let float: Vec<u8> = (0..40_000).flat_map(|i| (((i as f32) * 0.01).sin() * 1.3).to_le_bytes()).collect();
    let cases: Vec<(&str, u16, u16, u32, u16, Vec<u8>)> = vec![
        ("u8", 1, 1, 8000, 8, samples(20_000, 1, 1, 1)),
        ("s16", 1, 2, 44100, 16, samples(60_000, 2, 2, 2)),
        ("s24x6", 1, 6, 48000, 24, samples(30_000, 6, 3, 3)),
        ("s32", 1, 2, 96000, 32, samples(30_000, 2, 4, 4)),
        ("f32", 3, 2, 48000, 32, float),
        ("empty", 1, 2, 16000, 16, vec![]),
        ("odd_rate", 1, 1, 11025, 16, samples(1, 1, 2, 5)),
    ];
    for (name, tag, ch, rate, bits, data) in &cases {
        let (src, enc, dec) = (d.join(format!("{name}.wav")), d.join(format!("{name}.omac")), d.join(format!("{name}.out.wav")));
        std::fs::write(&src, wav(*tag, *ch, *rate, *bits, data)).unwrap();
        ok(&["encode", "-f", src.to_str().unwrap(), "-o", enc.to_str().unwrap(), "--tag", "TITLE=x"]);
        assert!(ok(&["verify", enc.to_str().unwrap()]).contains("MD5 matches"), "{name}");
        ok(&["decode", "-f", enc.to_str().unwrap(), "-o", dec.to_str().unwrap()]);
        let out = std::fs::read(&dec).unwrap();
        assert!(wav_data(&out) == &data[..], "{name}: decoded samples differ");
        let info = ok(&["info", enc.to_str().unwrap()]);
        assert!(info.contains(&format!("{rate} Hz")) && info.contains("TITLE=x"), "{name}: {info}");

        // The same through pipes, in the stream layout, at another level.
        let mut e = omac().args(["encode", "-", "-l", "3"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let input = wav(*tag, *ch, *rate, *bits, data);
        let mut stdin = e.stdin.take().unwrap();
        let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
        let stream = e.wait_with_output().unwrap();
        writer.join().unwrap();
        assert!(stream.status.success(), "{name}: {}", String::from_utf8_lossy(&stream.stderr));
        let mut dcmd = omac().args(["decode", "-"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let mut stdin = dcmd.stdin.take().unwrap();
        let bytes = stream.stdout.clone();
        let writer = std::thread::spawn(move || stdin.write_all(&bytes).unwrap());
        let piped = dcmd.wait_with_output().unwrap();
        writer.join().unwrap();
        assert!(piped.status.success(), "{name}: {}", String::from_utf8_lossy(&piped.stderr));
        // A WAV written to a pipe cannot state its length: the data runs to the end.
        let at = piped.stdout.windows(4).position(|w| w == b"data").unwrap() + 8;
        assert!(&piped.stdout[at..] == &data[..], "{name}: piped samples differ");
    }
}

#[test]
fn tags_layouts_and_recovery() {
    let d = dir("cli_misc");
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    let data = samples(100_000, 2, 2, 9);
    std::fs::write(p("a.wav"), wav(1, 2, 16000, 16, &data)).unwrap();
    ok(&["encode", "-f", &p("a.wav"), "-o", &p("a.omac"), "--tag", "TITLE=one", "--tag", "ARTIST=x", "--tag", "ARTIST=y"]);
    assert_eq!(ok(&["tag", &p("a.omac")]), "TITLE=one\nARTIST=x\nARTIST=y\n");
    let before = std::fs::read(p("a.omac")).unwrap();
    // Fits in the default padding: only the head of the file changes.
    assert!(ok(&["tag", &p("a.omac"), "--set", "TITLE=two", "--remove", "artist", "--set", "YEAR=2026"]).contains("in place"));
    let after = std::fs::read(p("a.omac")).unwrap();
    assert!(after.len() == before.len() && after[8192..] == before[8192..]);
    assert_eq!(ok(&["tag", &p("a.omac")]), "TITLE=two\nYEAR=2026\n");
    // Larger than the padding: rewritten, still valid.
    let big = format!("NOTE={}", "n".repeat(10_000));
    assert!(ok(&["tag", &p("a.omac"), "--set", &big]).contains("rewritten"));
    assert!(ok(&["verify", &p("a.omac")]).contains("MD5 matches"));
    assert!(ok(&["tag", &p("a.omac"), "--clear"]).contains("in place"));
    assert_eq!(ok(&["tag", &p("a.omac")]), "");

    // Layout conversion keeps the audio, the tags and the checksum.
    ok(&["encode", "-f", "--stream", "-b", "1024", &p("a.wav"), "-o", &p("s.omac"), "--tag", "K=v"]);
    assert!(ok(&["info", &p("s.omac")]).contains("stream layout"));
    ok(&["convert", "-f", &p("s.omac"), "--indexed", "-o", &p("i.omac")]);
    ok(&["convert", "-f", &p("i.omac"), "--stream", "-o", &p("s2.omac")]);
    assert!(std::fs::read(p("s.omac")).unwrap() == std::fs::read(p("s2.omac")).unwrap());
    for f in ["s.omac", "i.omac"] {
        assert!(ok(&["verify", &p(f)]).contains("MD5 matches"));
        ok(&["decode", "-f", &p(f), "-o", &p("o.wav")]);
        assert!(wav_data(&std::fs::read(p("o.wav")).unwrap()) == &data[..]);
    }

    // A recording that stopped mid-write, and one with a damaged block.
    let s = std::fs::read(p("s.omac")).unwrap();
    std::fs::write(p("cut.omac"), &s[..s.len() / 2]).unwrap();
    assert!(ok(&["recover", "-f", &p("cut.omac"), "-o", &p("r.omac")]).contains("0 lost"));
    ok(&["decode", "-f", &p("r.omac"), "-o", &p("r.wav")]);
    let r = std::fs::read(p("r.wav")).unwrap();
    let got = wav_data(&r);
    assert!(!got.is_empty() && got.len() % (1024 * 4) == 0 && got == &data[..got.len()]);
    let mut bad = s.clone();
    bad[s.len() / 2] ^= 0x55;
    std::fs::write(p("bad.omac"), &bad).unwrap();
    let (good, out, _) = run(&["verify", &p("bad.omac")]);
    assert!(!good && out.contains("FAILED"));
    assert!(ok(&["recover", "-f", &p("bad.omac"), "-o", &p("r2.omac")]).contains("1 lost"));
    ok(&["verify", &p("r2.omac")]);

    // Mistakes are reported, not acted on.
    assert!(!run(&["encode", &p("a.wav"), "-o", &p("a.omac")]).0, "must not overwrite without -f");
    assert!(!run(&["decode", &p("missing.omac")]).0);
    assert!(!run(&["frobnicate"]).0);
    std::fs::write(p("not.wav"), b"hello, this is not audio").unwrap();
    assert!(!run(&["encode", "-f", &p("not.wav")]).0);
}

/// FLAC input, when a `flac` encoder is at hand to make the file
/// (`OMAC_TEST_FLAC=/path/to/flac`, or `flac` on PATH).
#[test]
fn flac_conversion_keeps_tags_and_md5() {
    let flac = std::env::var("OMAC_TEST_FLAC").unwrap_or_else(|_| "flac".into());
    if Command::new(&flac).arg("--version").output().is_err() {
        eprintln!("skipped: no flac encoder");
        return;
    }
    let d = dir("cli_flac");
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    for (name, ch, bits) in [("a16", 2u16, 16u16), ("a24", 2, 24), ("a8", 1, 8)] {
        let data = samples(80_000, ch as usize, bits as usize / 8, 3);
        std::fs::write(p("in.wav"), wav(1, ch, 44100, bits, &data)).unwrap();
        let st = Command::new(&flac)
            .args(["-s", "-f", "--tag", "TITLE=Song ✓", "--tag", "ARTIST=A", "--tag", "ARTIST=B", "-o", &p("in.flac"), &p("in.wav")])
            .status()
            .unwrap();
        assert!(st.success());
        let out = p(&format!("{name}.omac"));
        ok(&["encode", "-f", &p("in.flac"), "-o", &out]);
        assert!(ok(&["verify", &out]).contains("MD5 matches"));
        let tags = ok(&["tag", &out]);
        assert!(tags.contains("TITLE=Song ✓\n") && tags.contains("ARTIST=A\nARTIST=B\n"), "{tags}");
        ok(&["decode", "-f", &out, "-o", &p("out.wav")]);
        assert!(wav_data(&std::fs::read(p("out.wav")).unwrap()) == &data[..], "{name}");
        // The stored MD5 is the one in the FLAC file's STREAMINFO (bytes 26..42 of the file).
        let f = std::fs::read(p("in.flac")).unwrap();
        let md5: String = f[26..42].iter().map(|b| format!("{b:02x}")).collect();
        assert!(ok(&["info", &out]).contains(&md5), "{name}: MD5 differs from FLAC's");
    }
}
