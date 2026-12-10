//! `LogBackend`: prints the work-level calls it is given (a trace of what a
//! real backend would do), up to a limit.

use crate::backend::*;
use crate::d3d::*;
use crate::objects::Object;
use std::io::Write;

pub struct LogBackend<W: Write> {
    pub out: W,
    pub limit: usize,
    pub lines: usize,
}

impl<W: Write> LogBackend<W> {
    pub fn new(out: W, limit: usize) -> Self {
        LogBackend { out, limit, lines: 0 }
    }
    fn line(&mut self, s: String) {
        self.lines += 1;
        if self.lines <= self.limit {
            let _ = writeln!(self.out, "{s}");
        } else if self.lines == self.limit + 1 {
            let _ = writeln!(self.out, "... (log limit reached)");
        }
    }
}

impl<W: Write> Backend for LogBackend<W> {
    fn begin_present(&mut self, p: &PresentInfo) {
        self.line(format!("begin_present {} (frame {}, {} calls)", p.index + 1, p.frame, p.calls));
    }
    fn end_present(&mut self, p: &PresentInfo) {
        self.line(format!("end_present {}", p.index + 1));
    }
    fn create_object(&mut self, o: &Object) {
        self.line(format!("create_object {:#x} {}", o.id, o.kind.name()));
    }
    fn begin_list(&mut self, l: Id, a: Id, p: Id) {
        self.line(format!("begin_list {l:#x} allocator {a:#x} pipeline {p:#x}"));
    }
    fn end_list(&mut self, l: Id) {
        self.line(format!("end_list {l:#x}"));
    }
    fn submit(&mut self, q: Id, l: &[Id]) {
        self.line(format!("submit queue {q:#x} lists {}", l.len()));
    }
    fn signal(&mut self, q: Id, f: Id, v: u64) {
        self.line(format!("signal queue {q:#x} fence {f:#x} = {v}"));
    }
    fn wait(&mut self, q: Id, f: Id, v: u64) {
        self.line(format!("wait queue {q:#x} fence {f:#x} >= {v}"));
    }
    fn present(&mut self, q: Id, r: &[Id]) {
        self.line(format!("present queue {q:#x} resources {r:x?}"));
    }
    fn set_pipeline(&mut self, p: Id) {
        self.line(format!("set_pipeline {p:#x}"));
    }
    fn set_targets(&mut self, t: &[TargetRef], d: Option<TargetRef>) {
        self.line(format!("set_targets {:x?} depth {:x?}", t.iter().map(|t| t.resource).collect::<Vec<_>>(), d.map(|t| t.resource)));
    }
    fn set_viewports(&mut self, v: &[Viewport]) {
        self.line(format!("set_viewports {v:?}"));
    }
    fn set_topology(&mut self, t: u32) {
        self.line(format!("set_topology {t}"));
    }
    fn draw(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.line(format!("draw {a} {b} {c} {d}"));
    }
    fn draw_indexed(&mut self, a: u32, b: u32, c: u32, d: i32, e: u32) {
        self.line(format!("draw_indexed {a} {b} {c} {d} {e}"));
    }
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.line(format!("dispatch {x} {y} {z}"));
    }
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        self.line(format!("dispatch_mesh {x} {y} {z}"));
    }
    fn execute_indirect(&mut self, s: Id, m: u32, a: Id, ao: u64, c: Id, co: u64) {
        self.line(format!("execute_indirect sig {s:#x} max {m} args {a:#x}+{ao:#x} count {c:#x}+{co:#x}"));
    }
    fn clear_uav(&mut self, u: &UavRef, v: [u32; 4], float: bool, r: &[Rect]) {
        self.line(format!("clear_uav {:#x} res {:#x} {v:x?} float {float} rects {}", u.handle, u.resource, r.len()));
    }
    fn clear_rtv(&mut self, t: TargetRef, c: [f32; 4], r: &[Rect]) {
        self.line(format!("clear_rtv {:#x} {c:?} rects {}", t.resource, r.len()));
    }
    fn clear_dsv(&mut self, t: TargetRef, f: u32, d: f32, s: u8, _r: &[Rect]) {
        self.line(format!("clear_dsv {:#x} flags {f} depth {d} stencil {s}", t.resource));
    }
    fn copy_buffer_region(&mut self, d: Id, dof: u64, s: Id, sof: u64, l: u64) {
        self.line(format!("copy_buffer_region {d:#x}+{dof:#x} <- {s:#x}+{sof:#x} len {l:#x}"));
    }
    fn barrier(&mut self, b: &[ResBarrier]) {
        self.line(format!("barrier {} entries", b.len()));
    }
}
