use frame::backend::*;
use frame::views::{Resolved, View};
struct B(usize);
impl Backend for B {
    fn write_view(&mut self, v: &SlotView) {
        if let Resolved::View(View::Placed { unordered, resource, desc }) = &v.resolved {
            if resource[0] == 1 && self.0 < 14 {
                self.0 += 1;
                println!("uav {unordered} res {:x?}\n    desc {:x?}", &resource[..8], desc);
            }
        }
    }
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scan = frame::scan::Scan::open(std::path::Path::new(&a[1])).unwrap();
    let mut rep = frame::replay::Replayer::new(&scan).unwrap();
    rep.run(2, &mut B(0));
}
