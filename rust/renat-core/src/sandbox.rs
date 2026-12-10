//! OS isolation for untrusted (AI-generated) code — Rust port of `genesis/sandbox.py` `run()`.
//!
//! Same mechanism, same layout (verified by the same adversarial tests through the Python adapter):
//! user+mount+pid+net namespaces via util-linux `unshare`; a fresh tmpfs root with /usr /lib* /bin /sbin /etc and the
//! caller's read-only paths bind-mounted read-only; private /proc, noexec /tmp, /dev null/zero/urandom/random;
//! hidden dirs masked; only the workdir writable; `env -i`; rlimits (CPU, AS, FSIZE, NOFILE); wall-clock timeout
//! that kills the whole process group. Residual risks are the Python module's list (shared kernel, no seccomp, ...).

use serde::{Deserialize, Serialize};
use std::io::Read;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Deserialize)]
pub struct Spec {
    pub argv: Vec<String>,
    pub ro: Vec<String>,
    #[serde(default)]
    pub hide: Vec<String>,
    pub workdir: String,
    pub root: String,
    pub env: Vec<(String, String)>,
    pub timeout_s: f64,
    pub cpu_s: u64,
    pub mem_mb: u64,
    pub fsize_mb: u64,
}

#[derive(Serialize)]
pub struct Outcome {
    pub status: String,
    pub returncode: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub isolation: String,
}

/// POSIX shell single-quote (same result class as Python shlex.quote).
pub fn q(s: &str) -> String {
    if !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "@%+=:,./-_".contains(c)) {
        return s.to_string();
    }
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

pub fn script(sp: &Spec) -> String {
    let mut s = vec![
        "set -eu".to_string(),
        format!("R={}", q(&sp.root)),
        r#"mount -t tmpfs -o size=16m,mode=755,nosuid,nodev tmpfs "$R""#.into(),
        r#"bindro() { [ -e "$1" ] || return 0; mkdir -p "$R$1"; mount --rbind "$1" "$R$1"; mount -o remount,bind,ro "$R$1"; }"#.into(),
        r#"for d in /usr /lib /lib64 /lib32 /bin /sbin /etc; do bindro "$d"; done"#.into(),
        r#"mkdir -p "$R/proc" "$R/dev" "$R/tmp""#.into(),
        r#"mount -t proc -o nosuid,nodev,noexec proc "$R/proc""#.into(),
        r#"mount -t tmpfs -o size=64m,nosuid,nodev,noexec tmpfs "$R/tmp""#.into(),
        r#"for n in null zero urandom random; do touch "$R/dev/$n"; mount --bind "/dev/$n" "$R/dev/$n"; done"#.into(),
    ];
    let mut ro = sp.ro.clone();
    ro.sort();
    ro.dedup();
    for p in &ro {
        s.push(format!("bindro {}", q(p)));
    }
    for h in &sp.hide {
        s.push(format!(r#"if [ -d "$R"{h} ]; then mount -t tmpfs -o size=1m,mode=0555 tmpfs "$R"{h}; fi"#, h = q(h)));
    }
    s.push(format!(r#"mkdir -p "$R"{}"#, q(&sp.workdir)));
    s.push(format!(r#"mount --bind {} "$R"{}"#, q(&sp.workdir), q(&sp.workdir)));
    let env_kv: Vec<String> = sp.env.iter().map(|(k, v)| format!("{k}={}", q(v))).collect();
    let inner = format!("cd {} && exec {}", q(&sp.workdir), sp.argv.iter().map(|a| q(a)).collect::<Vec<_>>().join(" "));
    s.push(format!(r#"exec env -i {} chroot "$R" sh -c {}"#, env_kv.join(" "), q(&inner)));
    s.join("\n")
}

fn setrl(res: libc::__rlimit_resource_t, v: u64) -> std::io::Result<()> {
    let r = libc::rlimit { rlim_cur: v, rlim_max: v };
    if unsafe { libc::setrlimit(res, &r) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

pub fn run(sp: &Spec) -> Outcome {
    let iso = "namespaces+ro-root+rlimits".to_string();
    let mut cmd = Command::new("unshare");
    cmd.args(["--user", "--map-root-user", "--net", "--mount", "--pid", "--fork", "--mount-proc", "sh", "-c", &script(sp)])
        .env_clear()
        .envs(sp.env.iter().cloned())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let (cpu, mem, fsize) = (sp.cpu_s, sp.mem_mb << 20, sp.fsize_mb << 20);
    unsafe {
        cmd.pre_exec(move || {
            setrl(libc::RLIMIT_CPU, cpu)?;
            setrl(libc::RLIMIT_AS, mem)?;
            setrl(libc::RLIMIT_FSIZE, fsize)?;
            setrl(libc::RLIMIT_NOFILE, 256)?;
            libc::setsid();
            Ok(())
        });
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Outcome { status: "no_isolation".into(), returncode: None, stdout: String::new(), stderr: e.to_string(), isolation: "none".into() },
    };
    let mut so = child.stdout.take().unwrap();
    let mut se = child.stderr.take().unwrap();
    let t_out = std::thread::spawn(move || { let mut b = Vec::new(); let _ = so.read_to_end(&mut b); b });
    let t_err = std::thread::spawn(move || { let mut b = Vec::new(); let _ = se.read_to_end(&mut b); b });
    let t0 = Instant::now();
    let pid = child.id() as i32;
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break Some(st);
        }
        if t0.elapsed() > Duration::from_secs_f64(sp.timeout_s) {
            unsafe { libc::kill(-pid, libc::SIGKILL) }; // whole session/process group
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let out = String::from_utf8_lossy(&t_out.join().unwrap()).into_owned();
    let err = String::from_utf8_lossy(&t_err.join().unwrap()).into_owned();
    let _ = std::fs::remove_dir_all(Path::new(&sp.root));
    match status {
        None => Outcome { status: "timeout".into(), returncode: None, stdout: String::new(), stderr: String::new(), isolation: iso },
        Some(st) => {
            use std::os::unix::process::ExitStatusExt;
            // Python reports a signal death as -signum
            let rc = st.code().unwrap_or_else(|| -st.signal().unwrap_or(0));
            let status = if rc == 0 { "ok" } else if rc == -24 || rc == 152 { "cpu_limit" } else { "error" };
            let tail: String = { let c: Vec<char> = err.chars().collect(); c[c.len().saturating_sub(4000)..].iter().collect() };
            Outcome { status: status.into(), returncode: Some(rc), stdout: out, stderr: tail, isolation: iso }
        }
    }
}
