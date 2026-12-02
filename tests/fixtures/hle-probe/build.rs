fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:boxon-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}
