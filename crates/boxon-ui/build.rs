//! Compiles the Machined Case Slint UI entry point for `boxon-ui`.

fn main() {
    slint_build::compile("ui/shells/app.slint").expect("compile Machined Case Slint UI");
}
