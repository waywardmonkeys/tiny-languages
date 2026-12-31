//! Turtle graphics state, host ABI bindings, and zero-dependency SVG & PNG
//! renderer for `tiny_logo` tapes running on `execution_tape::vm::Vm`.

use crate::compiler::{
    CompiledLogo, SYM_ARC, SYM_CLEAR, SYM_FD, SYM_GLOBAL_GET, SYM_GLOBAL_SET, SYM_HEADING,
    SYM_HOME, SYM_PEN, SYM_PRINT_NUM, SYM_PRINT_STR, SYM_RANDOM, SYM_REP_POP, SYM_REP_PUSH,
    SYM_REP_SET, SYM_REPCOUNT, SYM_RT, SYM_SET_COLOR_IDX, SYM_SET_COLOR_NAME, SYM_SET_COLOR_RGB,
    SYM_SET_PENSIZE, SYM_SETH, SYM_SETX, SYM_SETXY, SYM_SETY, SYM_SHOW_TURTLE, SYM_XCOR, SYM_YCOR,
};
use execution_tape::host::{HostContext, HostError, HostSig, ValueRef};
use execution_tape::host_binding::HostFunctions;
use execution_tape::module::ValueType;
use execution_tape::trace::TraceMask;
use execution_tape::value::{FuncId, FuncRef, Value};
use execution_tape::vm::{Limits, TrapInfo, Vm};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::io::Write;
use std::sync::Arc;

/// Classic 16-color UCBLogo palette (RGB).
const UCBLOGO_PALETTE: [(u8, u8, u8); 16] = [
    (0, 0, 0),       // 0 black
    (0, 0, 255),     // 1 blue
    (0, 180, 0),     // 2 green
    (0, 180, 180),   // 3 cyan
    (220, 30, 30),   // 4 red
    (200, 0, 200),   // 5 magenta
    (230, 200, 0),   // 6 yellow
    (255, 255, 255), // 7 white
    (150, 90, 40),   // 8 brown
    (210, 165, 110), // 9 tan
    (34, 139, 34),   // 10 forest
    (64, 224, 208),  // 11 aqua
    (250, 128, 114), // 12 salmon
    (138, 43, 226),  // 13 purple
    (255, 140, 0),   // 14 orange
    (128, 128, 128), // 15 gray
];

/// A single drawn line segment in Logo world coordinates (origin `(0, 0)` at center,
/// `+X` right, `+Y` up, heading `0°` = North / straight up, clockwise positive).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub color: (u8, u8, u8),
    pub width: f64,
}

/// Mutable turtle, canvas, global variables, and print output for one Logo run.
pub struct LogoHostState<W> {
    pub writer: W,
    pub x: f64,
    pub y: f64,
    /// Heading in degrees: `0` = North (+Y), `90` = East (+X), clockwise.
    pub heading: f64,
    pub pen_down: bool,
    pub pen_color: (u8, u8, u8),
    pub pen_size: f64,
    pub show_turtle: bool,
    pub bg_color: (u8, u8, u8),
    pub segments: Vec<Segment>,
    rep_stack: Vec<f64>,
    globals: HashMap<String, f64>,
    rng_state: u64,
}

impl<W> LogoHostState<W> {
    pub fn new(writer: W) -> Self {
        Self {
            writer,
            x: 0.0,
            y: 0.0,
            heading: 0.0,
            pen_down: true,
            pen_color: (20, 40, 120),
            pen_size: 1.5,
            show_turtle: false,
            bg_color: (255, 255, 255),
            segments: Vec::new(),
            rep_stack: Vec::new(),
            globals: HashMap::new(),
            rng_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn with_bg(mut self, rgb: (u8, u8, u8)) -> Self {
        self.bg_color = rgb;
        self
    }

    fn move_to(&mut self, nx: f64, ny: f64) {
        if self.pen_down {
            self.segments.push(Segment {
                x0: self.x,
                y0: self.y,
                x1: nx,
                y1: ny,
                color: self.pen_color,
                width: self.pen_size,
            });
        }
        self.x = nx;
        self.y = ny;
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    /// Render the drawn segments as a crisp standalone SVG document (`width` × `height`).
    pub fn render_svg(&self, width: u32, height: u32) -> String {
        use std::fmt::Write as _;
        let cx = f64::from(width) * 0.5;
        let cy = f64::from(height) * 0.5;
        let (br, bg, bb) = self.bg_color;
        let mut out = String::with_capacity(self.segments.len() * 80 + 256);
        let _ = writeln!(
            out,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">"#
        );
        let _ = writeln!(
            out,
            r##"  <rect width="100%" height="100%" fill="#{br:02x}{bg:02x}{bb:02x}"/>"##
        );
        for seg in &self.segments {
            let sx0 = cx + seg.x0;
            let sy0 = cy - seg.y0;
            let sx1 = cx + seg.x1;
            let sy1 = cy - seg.y1;
            let (r, g, b) = seg.color;
            let _ = writeln!(
                out,
                r##"  <line x1="{sx0:.2}" y1="{sy0:.2}" x2="{sx1:.2}" y2="{sy1:.2}" stroke="#{r:02x}{g:02x}{b:02x}" stroke-width="{w:.2}" stroke-linecap="round"/>"##,
                w = seg.width
            );
        }
        if self.show_turtle {
            let tx = cx + self.x;
            let ty = cy - self.y;
            let rad = self.heading * PI / 180.0;
            let tip = (tx + rad.sin() * 12.0, ty - rad.cos() * 12.0);
            let left_a = (self.heading - 140.0) * PI / 180.0;
            let right_a = (self.heading + 140.0) * PI / 180.0;
            let p1 = (tx + left_a.sin() * 9.0, ty - left_a.cos() * 9.0);
            let p2 = (tx + right_a.sin() * 9.0, ty - right_a.cos() * 9.0);
            let _ = writeln!(
                out,
                r##"  <polygon points="{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}" fill="none" stroke="#008800" stroke-width="1.5"/>"##,
                tip.0, tip.1, p1.0, p1.1, p2.0, p2.1
            );
        }
        out.push_str("</svg>\n");
        out
    }

    /// Rasterize the drawn segments into an anti-aliased RGB framebuffer (`width` × `height`)
    /// and encode it as a valid uncompressed-DEFLATE PNG (zero external crate dependencies!).
    pub fn render_png(&self, width: u32, height: u32) -> Vec<u8> {
        let w = width as usize;
        let h = height as usize;
        let mut pixels = vec![0u8; w * h * 3];
        for px in pixels.as_chunks_mut::<3>().0 {
            px[0] = self.bg_color.0;
            px[1] = self.bg_color.1;
            px[2] = self.bg_color.2;
        }

        let cx = f64::from(width) * 0.5;
        let cy = f64::from(height) * 0.5;

        for seg in &self.segments {
            draw_aa_segment(
                &mut pixels,
                w,
                h,
                cx + seg.x0,
                cy - seg.y0,
                cx + seg.x1,
                cy - seg.y1,
                seg.width,
                seg.color,
            );
        }

        if self.show_turtle {
            let tx = cx + self.x;
            let ty = cy - self.y;
            let rad = self.heading * PI / 180.0;
            let tip = (tx + rad.sin() * 12.0, ty - rad.cos() * 12.0);
            let left_a = (self.heading - 140.0) * PI / 180.0;
            let right_a = (self.heading + 140.0) * PI / 180.0;
            let p1 = (tx + left_a.sin() * 9.0, ty - left_a.cos() * 9.0);
            let p2 = (tx + right_a.sin() * 9.0, ty - right_a.cos() * 9.0);
            draw_aa_segment(
                &mut pixels,
                w,
                h,
                tip.0,
                tip.1,
                p1.0,
                p1.1,
                1.5,
                (0, 136, 0),
            );
            draw_aa_segment(&mut pixels, w, h, p1.0, p1.1, p2.0, p2.1, 1.5, (0, 136, 0));
            draw_aa_segment(
                &mut pixels,
                w,
                h,
                p2.0,
                p2.1,
                tip.0,
                tip.1,
                1.5,
                (0, 136, 0),
            );
        }

        encode_rgb_png(width, height, &pixels)
    }
}

/// Anti-aliased round-capped thick line rasterizer using point-to-segment distance.
#[allow(clippy::too_many_arguments)]
fn draw_aa_segment(
    pixels: &mut [u8],
    w: usize,
    h: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    stroke_width: f64,
    color: (u8, u8, u8),
) {
    let radius = (stroke_width * 0.5).max(0.5);
    let pad = radius + 1.5;
    let min_x = (x0.min(x1) - pad).floor().max(0.0) as isize;
    let max_x = (x0.max(x1) + pad).ceil().min((w - 1) as f64) as isize;
    let min_y = (y0.min(y1) - pad).floor().max(0.0) as isize;
    let max_y = (y0.max(y1) + pad).ceil().min((h - 1) as f64) as isize;
    if min_x > max_x || min_y > max_y {
        return;
    }

    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;

    for py in min_y..=max_y {
        let fy = py as f64 + 0.5;
        for px in min_x..=max_x {
            let fx = px as f64 + 0.5;
            let t = if len2 > 1e-12 {
                (((fx - x0) * dx + (fy - y0) * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cx = x0 + t * dx;
            let cy = y0 + t * dy;
            let dist = ((fx - cx) * (fx - cx) + (fy - cy) * (fy - cy)).sqrt();
            let alpha = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if alpha <= 0.0 {
                continue;
            }
            let idx = (py as usize * w + px as usize) * 3;
            let inv = 1.0 - alpha;
            pixels[idx] = (f64::from(color.0) * alpha + f64::from(pixels[idx]) * inv).round() as u8;
            pixels[idx + 1] =
                (f64::from(color.1) * alpha + f64::from(pixels[idx + 1]) * inv).round() as u8;
            pixels[idx + 2] =
                (f64::from(color.2) * alpha + f64::from(pixels[idx + 2]) * inv).round() as u8;
        }
    }
}

/// Minimal, standard-compliant RGB8 PNG encoder using stored zlib blocks
/// (100% pure Rust, zero extra dependencies!).
fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let row_bytes = width as usize * 3;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // filter type 0 (None)
        raw.extend_from_slice(&rgb[y * row_bytes..(y + 1) * row_bytes]);
    }

    // Wrap `raw` in a zlib stream of uncompressed DEFLATE stored blocks (max 65535B each)
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: no preset dict, fastest level, FCHECK valid (0x7801 % 31 == 0)
    let mut offset = 0usize;
    while offset < raw.len() {
        let chunk_len = (raw.len() - offset).min(65535);
        let is_final = offset + chunk_len == raw.len();
        zlib.push(u8::from(is_final)); // BFINAL | BTYPE=00 (stored)
        let len_u16 = chunk_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type 2 = truecolor RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn lookup_named_color(name: &str) -> (u8, u8, u8) {
    match name.to_ascii_lowercase().as_str() {
        "black" => UCBLOGO_PALETTE[0],
        "blue" => UCBLOGO_PALETTE[1],
        "green" => UCBLOGO_PALETTE[2],
        "cyan" => UCBLOGO_PALETTE[3],
        "red" => UCBLOGO_PALETTE[4],
        "magenta" => UCBLOGO_PALETTE[5],
        "yellow" => UCBLOGO_PALETTE[6],
        "white" => UCBLOGO_PALETTE[7],
        "brown" => UCBLOGO_PALETTE[8],
        "tan" => UCBLOGO_PALETTE[9],
        "forest" => UCBLOGO_PALETTE[10],
        "aqua" => UCBLOGO_PALETTE[11],
        "salmon" => UCBLOGO_PALETTE[12],
        "purple" | "violet" => UCBLOGO_PALETTE[13],
        "orange" => UCBLOGO_PALETTE[14],
        "gray" | "grey" => UCBLOGO_PALETTE[15],
        "gold" => (218, 165, 32),
        "navy" => (0, 0, 128),
        "teal" => (0, 128, 128),
        "pink" => (255, 105, 180),
        _ => UCBLOGO_PALETTE[0],
    }
}

fn h_fd<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(dist)] = args else {
        unreachable!("verified HostSig");
    };
    let rad = s.heading * PI / 180.0;
    let nx = s.x + dist * rad.sin();
    let ny = s.y + dist * rad.cos();
    s.move_to(nx, ny);
    Ok(0)
}

fn h_rt<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(deg)] = args else {
        unreachable!("verified HostSig");
    };
    s.heading = (s.heading + deg).rem_euclid(360.0);
    Ok(0)
}

fn h_pen<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Bool(down)] = args else {
        unreachable!("verified HostSig");
    };
    s.pen_down = *down;
    Ok(0)
}

fn h_home<W>(
    s: &mut LogoHostState<W>,
    _: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    s.move_to(0.0, 0.0);
    s.heading = 0.0;
    Ok(0)
}

fn h_clear<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Bool(reset_pos)] = args else {
        unreachable!("verified HostSig");
    };
    s.segments.clear();
    if *reset_pos {
        s.x = 0.0;
        s.y = 0.0;
        s.heading = 0.0;
    }
    Ok(0)
}

fn h_show_turtle<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Bool(vis)] = args else {
        unreachable!("verified HostSig");
    };
    s.show_turtle = *vis;
    Ok(0)
}

fn h_setxy<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(nx), ValueRef::F64(ny)] = args else {
        unreachable!("verified HostSig");
    };
    s.move_to(*nx, *ny);
    Ok(0)
}

fn h_setx<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(nx)] = args else {
        unreachable!("verified HostSig");
    };
    let ny = s.y;
    s.move_to(*nx, ny);
    Ok(0)
}

fn h_sety<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(ny)] = args else {
        unreachable!("verified HostSig");
    };
    let nx = s.x;
    s.move_to(nx, *ny);
    Ok(0)
}

fn h_seth<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(h)] = args else {
        unreachable!("verified HostSig");
    };
    s.heading = h.rem_euclid(360.0);
    Ok(0)
}

fn h_set_color_idx<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(v)] = args else {
        unreachable!("verified HostSig");
    };
    let idx = (v.round() as i64).rem_euclid(16) as usize;
    s.pen_color = UCBLOGO_PALETTE[idx];
    Ok(0)
}

fn h_set_color_name<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Str(name)] = args else {
        unreachable!("verified HostSig");
    };
    s.pen_color = lookup_named_color(name);
    Ok(0)
}

fn h_set_color_rgb<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(r), ValueRef::F64(g), ValueRef::F64(b)] = args else {
        unreachable!("verified HostSig");
    };
    s.pen_color = (
        r.clamp(0.0, 255.0).round() as u8,
        g.clamp(0.0, 255.0).round() as u8,
        b.clamp(0.0, 255.0).round() as u8,
    );
    Ok(0)
}

fn h_set_pensize<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(w)] = args else {
        unreachable!("verified HostSig");
    };
    s.pen_size = w.max(0.5);
    Ok(0)
}

fn h_arc<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    // UCBLogo `ARC angle radius`: draws an arc centered on the turtle without moving it!
    let [ValueRef::F64(angle), ValueRef::F64(radius)] = args else {
        unreachable!("verified HostSig");
    };
    if !s.pen_down || *radius <= 0.0 || angle.abs() < 1e-6 {
        return Ok(0);
    }
    let steps = ((angle.abs() / 4.0).ceil() as usize).clamp(4, 360);
    let start_deg = s.heading;
    let mut prev_x = s.x + radius * (start_deg * PI / 180.0).sin();
    let mut prev_y = s.y + radius * (start_deg * PI / 180.0).cos();
    for i in 1..=steps {
        let deg = start_deg + angle * (i as f64) / (steps as f64);
        let nx = s.x + radius * (deg * PI / 180.0).sin();
        let ny = s.y + radius * (deg * PI / 180.0).cos();
        s.segments.push(Segment {
            x0: prev_x,
            y0: prev_y,
            x1: nx,
            y1: ny,
            color: s.pen_color,
            width: s.pen_size,
        });
        prev_x = nx;
        prev_y = ny;
    }
    Ok(0)
}

fn h_xcor<W>(
    s: &mut LogoHostState<W>,
    _: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    rets[0] = Value::F64(s.x);
    Ok(0)
}

fn h_ycor<W>(
    s: &mut LogoHostState<W>,
    _: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    rets[0] = Value::F64(s.y);
    Ok(0)
}

fn h_heading<W>(
    s: &mut LogoHostState<W>,
    _: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    rets[0] = Value::F64(s.heading);
    Ok(0)
}

fn h_random<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(n)] = args else {
        unreachable!("verified HostSig");
    };
    let bound = n.trunc() as i64;
    if bound <= 0 {
        return Err(HostError::Failed);
    }
    let val = (s.next_rand() % (bound as u64)) as f64;
    rets[0] = Value::F64(val);
    Ok(0)
}

fn h_rep_push<W>(
    s: &mut LogoHostState<W>,
    _: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    s.rep_stack.push(1.0);
    Ok(0)
}

fn h_rep_set<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(v)] = args else {
        unreachable!("verified HostSig");
    };
    if let Some(top) = s.rep_stack.last_mut() {
        *top = *v;
    }
    Ok(0)
}

fn h_rep_pop<W>(
    s: &mut LogoHostState<W>,
    _: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    s.rep_stack.pop();
    Ok(0)
}

fn h_repcount<W>(
    s: &mut LogoHostState<W>,
    _: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    rets[0] = Value::F64(s.rep_stack.last().copied().unwrap_or(0.0));
    Ok(0)
}

fn h_global_set<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Str(name), ValueRef::F64(val)] = args else {
        unreachable!("verified HostSig");
    };
    s.globals.insert((*name).to_string(), *val);
    Ok(0)
}

fn h_global_get<W>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Str(name)] = args else {
        unreachable!("verified HostSig");
    };
    let val = *s.globals.get(*name).ok_or(HostError::Failed)?;
    rets[0] = Value::F64(val);
    Ok(0)
}

fn h_print_num<W: Write>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(v)] = args else {
        unreachable!("verified HostSig");
    };
    let text = if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}\n", v.round() as i64)
    } else {
        format!("{v}\n")
    };
    s.writer
        .write_all(text.as_bytes())
        .map_err(|_| HostError::Failed)?;
    let _ = s.writer.flush();
    Ok(0)
}

fn h_print_str<W: Write>(
    s: &mut LogoHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Str(txt)] = args else {
        unreachable!("verified HostSig");
    };
    let line = format!("{txt}\n");
    s.writer
        .write_all(line.as_bytes())
        .map_err(|_| HostError::Failed)?;
    let _ = s.writer.flush();
    Ok(0)
}

pub fn build_host_functions<W: Write + 'static>() -> HostFunctions<LogoHostState<W>> {
    let mut f = HostFunctions::new();
    let void_sig = || HostSig {
        args: vec![],
        rets: vec![],
    };
    let one_f64 = || HostSig {
        args: vec![ValueType::F64],
        rets: vec![],
    };
    let one_bool = || HostSig {
        args: vec![ValueType::Bool],
        rets: vec![],
    };
    let ret_f64 = || HostSig {
        args: vec![],
        rets: vec![ValueType::F64],
    };
    f.register(SYM_FD, one_f64(), h_fd).expect("fd");
    f.register(SYM_RT, one_f64(), h_rt).expect("rt");
    f.register(SYM_PEN, one_bool(), h_pen).expect("pen");
    f.register(SYM_HOME, void_sig(), h_home).expect("home");
    f.register(SYM_CLEAR, one_bool(), h_clear).expect("clear");
    f.register(SYM_SHOW_TURTLE, one_bool(), h_show_turtle)
        .expect("show_turtle");
    f.register(
        SYM_SETXY,
        HostSig {
            args: vec![ValueType::F64, ValueType::F64],
            rets: vec![],
        },
        h_setxy,
    )
    .expect("setxy");
    f.register(SYM_SETX, one_f64(), h_setx).expect("setx");
    f.register(SYM_SETY, one_f64(), h_sety).expect("sety");
    f.register(SYM_SETH, one_f64(), h_seth).expect("seth");
    f.register(SYM_SET_COLOR_IDX, one_f64(), h_set_color_idx)
        .expect("set_color_idx");
    f.register(
        SYM_SET_COLOR_NAME,
        HostSig {
            args: vec![ValueType::Str],
            rets: vec![],
        },
        h_set_color_name,
    )
    .expect("set_color_name");
    f.register(
        SYM_SET_COLOR_RGB,
        HostSig {
            args: vec![ValueType::F64, ValueType::F64, ValueType::F64],
            rets: vec![],
        },
        h_set_color_rgb,
    )
    .expect("set_color_rgb");
    f.register(SYM_SET_PENSIZE, one_f64(), h_set_pensize)
        .expect("set_pensize");
    f.register(
        SYM_ARC,
        HostSig {
            args: vec![ValueType::F64, ValueType::F64],
            rets: vec![],
        },
        h_arc,
    )
    .expect("arc");
    f.register(SYM_XCOR, ret_f64(), h_xcor).expect("xcor");
    f.register(SYM_YCOR, ret_f64(), h_ycor).expect("ycor");
    f.register(SYM_HEADING, ret_f64(), h_heading)
        .expect("heading");
    f.register(
        SYM_RANDOM,
        HostSig {
            args: vec![ValueType::F64],
            rets: vec![ValueType::F64],
        },
        h_random,
    )
    .expect("random");
    f.register(SYM_REP_PUSH, void_sig(), h_rep_push)
        .expect("rep_push");
    f.register(SYM_REP_SET, one_f64(), h_rep_set)
        .expect("rep_set");
    f.register(SYM_REP_POP, void_sig(), h_rep_pop)
        .expect("rep_pop");
    f.register(SYM_REPCOUNT, ret_f64(), h_repcount)
        .expect("repcount");
    f.register(
        SYM_GLOBAL_SET,
        HostSig {
            args: vec![ValueType::Str, ValueType::F64],
            rets: vec![],
        },
        h_global_set,
    )
    .expect("global_set");
    f.register(
        SYM_GLOBAL_GET,
        HostSig {
            args: vec![ValueType::Str],
            rets: vec![ValueType::F64],
        },
        h_global_get,
    )
    .expect("global_get");
    f.register(SYM_PRINT_NUM, one_f64(), h_print_num)
        .expect("print_num");
    f.register(
        SYM_PRINT_STR,
        HostSig {
            args: vec![ValueType::Str],
            rets: vec![],
        },
        h_print_str,
    )
    .expect("print_str");
    f
}

pub type LogoVm<W> = Vm<execution_tape::host_binding::BoundHost<LogoHostState<W>>>;

/// Execute a compiled Logo tape and return the VM (carrying all drawn turtle segments!).
pub fn run_compiled<W: Write + 'static>(
    compiled: &CompiledLogo,
    entry: FuncId,
    state: LogoHostState<W>,
    limits: Limits,
) -> Result<LogoVm<W>, TrapInfo> {
    run_compiled_traced(compiled, entry, state, limits, TraceMask::NONE, None)
}

/// Execute a compiled Logo program with an optional `execution_tape` `TraceSink`.
pub fn run_compiled_traced<W: Write + 'static>(
    compiled: &CompiledLogo,
    entry: FuncId,
    state: LogoHostState<W>,
    limits: Limits,
    mask: TraceMask,
    sink: Option<&mut dyn execution_tape::trace::TraceSink>,
) -> Result<LogoVm<W>, TrapInfo> {
    let funcs = build_host_functions::<W>();
    let verified = Arc::new(compiled.verified.clone());
    let bindings = funcs.bind(&verified).expect("Logo host signatures match");
    let mut vm = Vm::new(bindings.with_state(state), limits);
    let unit = vm.install(verified).expect("install verified Logo unit");
    vm.run(FuncRef::new(unit, entry), &[], mask, sink)?;
    Ok(vm)
}

/// Convenience helper: parse, compile, and run Logo source, returning `(stdout, host_state)`.
pub type CapturedRun = (String, LogoHostState<Vec<u8>>);

pub fn run_source_captured(source: &str) -> Result<CapturedRun, Box<dyn std::error::Error>> {
    let prog = crate::parser::parse_program(source)?;
    let (compiled, entry) = crate::compiler::compile_program("inline.logo", source, &prog)?;
    let state = LogoHostState::new(Vec::<u8>::new());
    let limits = Limits {
        fuel: 5_000_000,
        ..Limits::default()
    };
    let vm = run_compiled(&compiled, entry, state, limits)?;
    let out = String::from_utf8(vm.host().state().writer.clone())?;
    let segments = vm.host().state().segments.clone();
    let mut final_state = LogoHostState::new(Vec::<u8>::new());
    final_state.x = vm.host().state().x;
    final_state.y = vm.host().state().y;
    final_state.heading = vm.host().state().heading;
    final_state.pen_down = vm.host().state().pen_down;
    final_state.pen_color = vm.host().state().pen_color;
    final_state.pen_size = vm.host().state().pen_size;
    final_state.show_turtle = vm.host().state().show_turtle;
    final_state.bg_color = vm.host().state().bg_color;
    final_state.segments = segments;
    Ok((out, final_state))
}
