//! Compiles the Pit wall Slint UI entry point for `boxon-ui`.

fn main() {
    slint_build::compile("ui/shells/app.slint").expect("compile Pit wall Slint UI");
}
