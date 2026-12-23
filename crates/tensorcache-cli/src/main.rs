//! Tensor Cache command-line tool and runtime processes.

mod args;
mod commands;
mod server;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let result = args::parse(&argv).and_then(|(sub, flags)| commands::dispatch(&sub, &flags));
    let code = match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    };
    std::process::exit(code);
}
