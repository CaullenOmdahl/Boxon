//! `vicrec-shaders <folder> <outdir>`: writes every distinct shader
//! container of the capture as `<stage>-<hash>.bin` (BLAKE3, 16 bytes hex)
//! plus `index.tsv`: hash, stage, bytes, creations, pipelines using it in
//! the window (SetPipeline calls), first use (sequence number, present
//! number, 1-based; presents counted from the window's start).
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::PathBuf;
use vicrec::event::{Entry, Parsed, Reader};
use vicrec::pipeline;

#[derive(Default)]
struct Info {
    stage: String,
    bytes: usize,
    creations: u64,
    uses: u64,
    first_seq: Option<u64>,
    first_present: u32,
    first_pipeline: u64,
    magic: [u8; 4],
}

fn main() -> std::io::Result<()> {
    let mut a = std::env::args().skip(1);
    let folder = PathBuf::from(a.next().expect("usage: vicrec-shaders <folder> <outdir>"));
    let out = PathBuf::from(a.next().expect("usage: vicrec-shaders <folder> <outdir>"));
    std::fs::create_dir_all(&out)?;
    let mut shaders: BTreeMap<String, Info> = BTreeMap::new();
    // Pipeline object -> (stage hashes), as created (an address is reused
    // after GONE).
    let mut pipes: HashMap<u64, Vec<String>> = HashMap::new();
    let (mut present, mut written) = (1u32, 0u64);
    let mut set_pipeline_unknown = 0u64;
    let mut r = Reader::open(&folder.join("events.bin"))?;
    let mut failure = None;
    r.for_each(|e| {
        match e.parse() {
            Parsed::Create { entry, made, args, .. } if entry == Entry::CreatePipeline as u16 => {
                if let Some(d) = pipeline::parse(args) {
                    let mut hs = Vec::new();
                    for (stage, code) in d.shaders {
                        let h = pipeline::hash_hex(code);
                        let info = shaders.entry(h.clone()).or_default();
                        if info.creations == 0 {
                            info.stage = stage.to_owned();
                            info.bytes = code.len();
                            info.magic = code.get(..4).map_or([0; 4], |m| m.try_into().unwrap());
                            let path = out.join(format!("{stage}-{h}.bin"));
                            if let Err(err) = std::fs::write(&path, code) {
                                failure = Some(err);
                                return false;
                            }
                            written += 1;
                        }
                        info.creations += 1;
                        hs.push(h);
                    }
                    pipes.insert(made, hs);
                }
            }
            Parsed::Gone(o) => {
                pipes.remove(&o);
            }
            Parsed::Frame(_) => present += 1,
            Parsed::Call { entry, args, .. } if entry == Entry::SetPipeline as u16 => {
                let p = u64::from_le_bytes(args.get(..8).map_or([0; 8], |b| b.try_into().unwrap()));
                match pipes.get(&p) {
                    Some(hs) => {
                        for h in hs {
                            let info = shaders.get_mut(h).unwrap();
                            info.uses += 1;
                            if info.first_seq.is_none() {
                                info.first_seq = Some(e.seq);
                                info.first_present = present;
                                info.first_pipeline = p;
                            }
                        }
                    }
                    None => set_pipeline_unknown += 1,
                }
            }
            _ => {}
        }
        true
    })?;
    if let Some(e) = failure {
        return Err(e);
    }
    let mut idx = std::io::BufWriter::new(std::fs::File::create(out.join("index.tsv"))?);
    writeln!(idx, "hash\tstage\tbytes\tmagic\tfile\tcreations\tuses_in_window\tfirst_use_seq\tfirst_use_present\tfirst_use_pipeline")?;
    let mut by_stage: BTreeMap<&str, (u64, u64, u64)> = BTreeMap::new();
    for (h, i) in &shaders {
        let magic = String::from_utf8_lossy(&i.magic).replace(|c: char| !c.is_ascii_graphic(), "?");
        let (seq, pres, pipe) = match i.first_seq {
            Some(s) => (s.to_string(), i.first_present.to_string(), format!("{:#x}", i.first_pipeline)),
            None => ("-".into(), "-".into(), "-".into()),
        };
        writeln!(idx, "{h}\t{}\t{}\t{magic}\t{}-{h}.bin\t{}\t{}\t{seq}\t{pres}\t{pipe}", i.stage, i.bytes, i.stage, i.creations, i.uses)?;
        let s = by_stage.entry(i.stage.as_str()).or_default();
        s.0 += 1;
        s.1 += (i.uses > 0) as u64;
        s.2 += i.bytes as u64;
    }
    println!("{written} distinct containers written to {}", out.display());
    println!("stage          distinct  used-in-window     bytes");
    for (s, (n, used, b)) in by_stage {
        println!("{s:<14}{n:>9}{used:>16}{b:>11}");
    }
    println!("SetPipeline calls naming a pipeline created in this process before the window is unknown to the log: {set_pipeline_unknown}");
    Ok(())
}
