//! isa-disasm <container.bin>: every native program of a console shader container (`<stage>-<hash>.bin`, as
//! translate-dir reads them) as `offset: instruction` lines in SP3 syntax, after `;` lines with the stage I/O
//! (inputs, export patches), the root parameters and the resources the code uses. `--words` also prints each
//! instruction's dwords (for hand-built test programs).
use boxon_vkshader::{Container, FourCC, gfx10, native_programs};

fn main() {
    let words = std::env::args().any(|a| a == "--words");
    let Some(p) = std::env::args().skip(1).find(|a| a != "--words") else {
        eprintln!("usage: isa-disasm [--words] <container.bin>");
        std::process::exit(2);
    };
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
    let c = Container::parse(&bytes).unwrap_or_else(|e| panic!("{p}: not a container: {e:?}"));
    let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).expect("no DXIL/ACCC part");
    for n in native_programs(part.data).expect("native programs") {
        println!("; {:?} wave64={} I/O: {:?}", n.stage, n.wave64, n.io);
        for l in &n.layout {
            println!("; {l:?}");
        }
        for u in &n.used {
            println!("; {u:?}");
        }
        match gfx10::decode(&n.code) {
            Ok(insts) => {
                for i in insts {
                    let t = match i.name() {
                        Some(_) => i.text(n.wave64),
                        None => format!("<{:?} {:#x}>", i.encoding, i.opcode),
                    };
                    if words {
                        let w: Vec<_> = i.words.iter().map(|w| format!("{w:08X}")).collect();
                        println!("{:06x}: {:<28} {t}", i.offset, w.join(" "));
                    } else {
                        println!("{:06x}: {t}", i.offset);
                    }
                }
            }
            Err(e) => println!("; decode failed: {e}"),
        }
    }
}
