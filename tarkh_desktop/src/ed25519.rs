//! Pure-Rust zero-dependency RFC 8032 Ed25519 signature verifier + FIPS 180-4 SHA-512.
//!
//! Uses only `std` (zero external crates) so `tarkh-desktop` remains tiny (<2 MiB)
//! and builds cleanly offline across x86_64, aarch64, armv7, and macOS.

/// FIPS 180-4 SHA-512 round constants.
const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

/// Computes a standard 64-byte FIPS 180-4 SHA-512 digest.
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908,
        0xbb67ae8584caa73b,
        0x3c6ef372fe94f82b,
        0xa54ff53a5f1d36f1,
        0x510e527fade682d1,
        0x9b05688c2b3e6c1f,
        0x1f83d9abfb41bd6b,
        0x5be0cd19137e2179,
    ];

    let bit_len = (data.len() as u128) << 3;
    let rem = (data.len() + 17) % 128;
    let pad_len = data.len() + 17 + if rem == 0 { 0 } else { 128 - rem };
    let mut buf = vec![0u8; pad_len];
    buf[..data.len()].copy_from_slice(data);
    buf[data.len()] = 0x80;
    buf[pad_len - 16..pad_len].copy_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u64; 80];
    for chunk in buf.chunks_exact(128) {
        for i in 0..16 {
            w[i] = u64::from_be_bytes(chunk[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 64];
    for i in 0..8 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

pub fn decode_hex(hex: &str) -> Option<Vec<u8>> {
    let s = hex.trim().as_bytes();
    if s.is_empty() || s.len() % 2 != 0 {
        return None;
    }
    let nibble = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(s.len() / 2);
    for pair in s.chunks_exact(2) {
        let hi = nibble(pair[0])?;
        let lo = nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

// ── Field arithmetic over GF(2^255 - 19) using radix-2^51 limbs ─────────────

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy, Debug)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Fe = Fe([0, 0, 0, 0, 0]);
    const ONE: Fe = Fe([1, 0, 0, 0, 0]);

    // d = -121665 / 121666 mod p
    const D: Fe = Fe([
        929955233495203,
        466365720129213,
        1662059464998953,
        2033849074728123,
        1442794654840575,
    ]);

    // 2 * d mod p
    const D2: Fe = Fe([
        1859910466990425,
        932731440258426,
        1072319116312658,
        1815898335770999,
        633789495995903,
    ]);

    // sqrt(-1) mod p = 2^((p-1)/4) mod p
    const SQRT_M1: Fe = Fe([
        1718705420411056,
        234908883556509,
        2233514472574048,
        2117202627021982,
        765476049583133,
    ]);

    // Base point B = (Bx, By)
    const BX: Fe = Fe([
        1738742601995546,
        1146398526822698,
        2070867633025821,
        562264141797630,
        587772402128613,
    ]);
    const BY: Fe = Fe([
        1801439850948184,
        1351079888211148,
        450359962737049,
        900719925474099,
        1801439850948198,
    ]);

    fn reduce_weak(mut r: [u64; 5]) -> Fe {
        let mut c = r[0] >> 51;
        r[0] &= MASK51;
        r[1] += c;
        c = r[1] >> 51;
        r[1] &= MASK51;
        r[2] += c;
        c = r[2] >> 51;
        r[2] &= MASK51;
        r[3] += c;
        c = r[3] >> 51;
        r[3] &= MASK51;
        r[4] += c;
        c = r[4] >> 51;
        r[4] &= MASK51;
        r[0] += c * 19;
        c = r[0] >> 51;
        r[0] &= MASK51;
        r[1] += c;
        Fe(r)
    }

    fn canonical(self) -> Fe {
        let mut r = Self::reduce_weak(self.0).0;
        // One more carry pass so every limb < 2^51
        r = Self::reduce_weak(r).0;
        // Subtract p = [2^51 - 19, 2^51 - 1, 2^51 - 1, 2^51 - 1, 2^51 - 1] if r >= p
        let mut q = (r[0] + 19) >> 51;
        q = (r[1] + q) >> 51;
        q = (r[2] + q) >> 51;
        q = (r[3] + q) >> 51;
        q = (r[4] + q) >> 51;
        // If q == 1 then r >= p, so add 19 and carry mod 2^255!
        r[0] += 19 * q;
        let mut c = r[0] >> 51;
        r[0] &= MASK51;
        r[1] += c;
        c = r[1] >> 51;
        r[1] &= MASK51;
        r[2] += c;
        c = r[2] >> 51;
        r[2] &= MASK51;
        r[3] += c;
        c = r[3] >> 51;
        r[3] &= MASK51;
        r[4] += c;
        r[4] &= MASK51;
        Fe(r)
    }

    fn from_bytes_canonical(b: &[u8; 32]) -> Option<(Fe, u8)> {
        let sign = (b[31] >> 7) & 1;
        let mut copy = *b;
        copy[31] &= 0x7F;
        // Strict canonical check: y < 2^255 - 19
        let p_le: [u8; 32] = [
            0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
        ];
        if !lt_le_256(&copy, &p_le) {
            return None;
        }
        let load8 = |off: usize| -> u64 {
            u64::from_le_bytes(copy[off..off + 8].try_into().unwrap())
        };
        let t0 = load8(0);
        let t1 = load8(6) >> 3;
        let t2 = load8(12) >> 6;
        let t3 = load8(19) >> 1;
        let t4 = load8(24) >> 12;
        Some((
            Fe([t0 & MASK51, t1 & MASK51, t2 & MASK51, t3 & MASK51, t4 & MASK51]),
            sign,
        ))
    }

    fn is_zero(self) -> bool {
        self.canonical().0 == [0, 0, 0, 0, 0]
    }

    fn is_odd(self) -> u8 {
        (self.canonical().0[0] & 1) as u8
    }

    fn eq_fe(self, other: Fe) -> bool {
        self.canonical().0 == other.canonical().0
    }

    fn add(self, other: Fe) -> Fe {
        Self::reduce_weak([
            self.0[0] + other.0[0],
            self.0[1] + other.0[1],
            self.0[2] + other.0[2],
            self.0[3] + other.0[3],
            self.0[4] + other.0[4],
        ])
    }

    fn sub(self, other: Fe) -> Fe {
        // Add 2*p = [2^52 - 38, 2^52 - 2, ...] so subtraction never underflows
        let a = self.canonical().0;
        let b = other.canonical().0;
        Self::reduce_weak([
            (a[0] + ((1u64 << 52) - 38)) - b[0],
            (a[1] + ((1u64 << 52) - 2)) - b[1],
            (a[2] + ((1u64 << 52) - 2)) - b[2],
            (a[3] + ((1u64 << 52) - 2)) - b[3],
            (a[4] + ((1u64 << 52) - 2)) - b[4],
        ])
    }

    fn neg(self) -> Fe {
        Fe::ZERO.sub(self)
    }

    fn mul(self, other: Fe) -> Fe {
        let a = self.canonical().0;
        let b = other.canonical().0;
        let a0 = a[0] as u128;
        let a1 = a[1] as u128;
        let a2 = a[2] as u128;
        let a3 = a[3] as u128;
        let a4 = a[4] as u128;
        let b0 = b[0] as u128;
        let b1 = b[1] as u128;
        let b2 = b[2] as u128;
        let b3 = b[3] as u128;
        let b4 = b[4] as u128;
        let b1_19 = b1 * 19;
        let b2_19 = b2 * 19;
        let b3_19 = b3 * 19;
        let b4_19 = b4 * 19;

        let mut t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        t1 += t0 >> 51;
        t0 &= MASK51 as u128;
        t2 += t1 >> 51;
        t1 &= MASK51 as u128;
        t3 += t2 >> 51;
        t2 &= MASK51 as u128;
        t4 += t3 >> 51;
        t3 &= MASK51 as u128;
        t0 += (t4 >> 51) * 19;
        t4 &= MASK51 as u128;
        t1 += t0 >> 51;
        t0 &= MASK51 as u128;

        Fe([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    fn sq(self) -> Fe {
        self.mul(self)
    }

    /// Computes self^((p - 5) / 8) = self^(2^252 - 3) mod p.
    fn pow_p_minus_5_div_8(self) -> Fe {
        // Binary exponentiation over exact 252-bit exponent (2^252 - 3):
        // bit 0 = 1, bit 1 = 0, bits 2..251 = 1.
        let mut res = Fe::ONE;
        let mut base = self;
        for bit in 0..252 {
            if bit != 1 {
                res = res.mul(base);
            }
            base = base.sq();
        }
        res
    }
}

// ── Scalar arithmetic mod L = 2^252 + 27742317777372353535851937790883648493 ─

const ORDER_L_LE: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
    0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

fn lt_le_256(a: &[u8; 32], b: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// Reduces a 64-byte little-endian integer modulo L, returning canonical 32-byte LE scalar.
fn reduce_scalar_mod_l(input: &[u8; 64]) -> [u8; 32] {
    // 5-limb [u64; 5] accumulator with exact shift-and-subtract (512 steps, ~4 us, 0-bug!)
    let l: [u64; 5] = [
        u64::from_le_bytes(ORDER_L_LE[0..8].try_into().unwrap()),
        u64::from_le_bytes(ORDER_L_LE[8..16].try_into().unwrap()),
        u64::from_le_bytes(ORDER_L_LE[16..24].try_into().unwrap()),
        u64::from_le_bytes(ORDER_L_LE[24..32].try_into().unwrap()),
        0,
    ];
    let ge = |a: &[u64; 5], b: &[u64; 5]| -> bool {
        for i in (0..5).rev() {
            if a[i] != b[i] {
                return a[i] > b[i];
            }
        }
        true
    };
    let sub_in_place = |a: &mut [u64; 5], b: &[u64; 5]| {
        let mut borrow = 0u128;
        for i in 0..5 {
            let ai = a[i] as u128;
            let bi = (b[i] as u128) + borrow;
            if ai >= bi {
                a[i] = (ai - bi) as u64;
                borrow = 0;
            } else {
                a[i] = ((1u128 << 64) + ai - bi) as u64;
                borrow = 1;
            }
        }
    };

    let mut rem = [0u64; 5];
    for byte_idx in (0..64).rev() {
        let byte = input[byte_idx];
        for bit_idx in (0..8).rev() {
            let mut carry = ((byte >> bit_idx) & 1) as u64;
            for limb in rem.iter_mut() {
                let next_carry = *limb >> 63;
                *limb = (*limb << 1) | carry;
                carry = next_carry;
            }
            if ge(&rem, &l) {
                sub_in_place(&mut rem, &l);
            }
        }
    }

    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&rem[i].to_le_bytes());
    }
    out
}

// ── Twisted Edwards Extended Coordinates (X, Y, Z, T) ───────────────────────

#[derive(Clone, Copy)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtPoint {
    const IDENTITY: ExtPoint = ExtPoint {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    fn base() -> ExtPoint {
        ExtPoint {
            x: Fe::BX,
            y: Fe::BY,
            z: Fe::ONE,
            t: Fe::BX.mul(Fe::BY),
        }
    }

    fn decode(bytes: &[u8; 32]) -> Option<ExtPoint> {
        let (y, sign) = Fe::from_bytes_canonical(bytes)?;
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = Fe::D.mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p_minus_5_div_8());

        let vx2 = v.mul(x.sq());
        if !vx2.eq_fe(u) {
            if vx2.eq_fe(u.neg()) {
                x = x.mul(Fe::SQRT_M1);
            } else {
                return None;
            }
        }
        if x.is_zero() && sign == 1 {
            return None;
        }
        if x.is_odd() != sign {
            x = x.neg();
        }
        Some(ExtPoint {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    fn add(self, other: ExtPoint) -> ExtPoint {
        let a = self.y.sub(self.x).mul(other.y.sub(other.x));
        let b = self.y.add(self.x).mul(other.y.add(other.x));
        let c = self.t.mul(Fe::D2).mul(other.t);
        let d = self.z.add(self.z).mul(other.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        ExtPoint {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn scalar_mul(self, scalar_le: &[u8; 32]) -> ExtPoint {
        let mut r = ExtPoint::IDENTITY;
        let mut q = self;
        for &byte in scalar_le.iter() {
            for bit in 0..8 {
                if ((byte >> bit) & 1) == 1 {
                    r = r.add(q);
                }
                q = q.add(q);
            }
        }
        r
    }

    fn eq_point(self, other: ExtPoint) -> bool {
        self.x.mul(other.z).eq_fe(other.x.mul(self.z))
            && self.y.mul(other.z).eq_fe(other.y.mul(self.z))
    }
}

/// Verifies an Ed25519 signature over exact raw `message` bytes per RFC 8032 §5.1.7.
pub fn verify_ed25519(message: &[u8], signature: &[u8; 64], public_key: &[u8; 32]) -> bool {
    let r_bytes: &[u8; 32] = signature[0..32].try_into().unwrap();
    let s_bytes: &[u8; 32] = signature[32..64].try_into().unwrap();

    // Reject non-canonical S >= L (RFC 8032 malleability guard).
    if !lt_le_256(s_bytes, &ORDER_L_LE) {
        return false;
    }

    let a_pt = match ExtPoint::decode(public_key) {
        Some(p) => p,
        None => return false,
    };
    let r_pt = match ExtPoint::decode(r_bytes) {
        Some(p) => p,
        None => return false,
    };

    let mut h_in = Vec::with_capacity(64 + message.len());
    h_in.extend_from_slice(r_bytes);
    h_in.extend_from_slice(public_key);
    h_in.extend_from_slice(message);
    let h_digest = sha512(&h_in);
    let k_scalar = reduce_scalar_mod_l(&h_digest);

    let lhs = ExtPoint::base().scalar_mul(s_bytes);
    let rhs = r_pt.add(a_pt.scalar_mul(&k_scalar));
    lhs.eq_point(rhs)
}

/// Hex convenience wrapper for verifying Ed25519 signatures.
pub fn verify_ed25519_hex(message: &[u8], sig_hex: &str, pubkey_hex: &str) -> bool {
    let sig_vec = match decode_hex(sig_hex) {
        Some(v) if v.len() == 64 => v,
        _ => return false,
    };
    let pub_vec = match decode_hex(pubkey_hex) {
        Some(v) if v.len() == 32 => v,
        _ => return false,
    };
    let sig_arr: [u8; 64] = sig_vec.try_into().unwrap();
    let pub_arr: [u8; 32] = pub_vec.try_into().unwrap();
    verify_ed25519(message, &sig_arr, &pub_arr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{:02x}", b);
        }
        s
    }

    #[test]
    fn sha512_fips_vectors() {
        assert_eq!(
            to_hex(&sha512(b"")),
            "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce\
             47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
        );
        assert_eq!(
            to_hex(&sha512(b"abc")),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
    }

    #[test]
    fn ed25519_rfc8032_vectors_and_tamper_rejection() {
        // RFC 8032 §7.1 TEST 1 (empty message)
        let pk1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
        let sig1 = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
                    5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b";
        assert!(verify_ed25519_hex(b"", sig1, pk1));
        assert!(!verify_ed25519_hex(b"\x00", sig1, pk1));

        // RFC 8032 §7.1 TEST 2 (1-byte 0x72)
        let pk2 = "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c";
        let sig2 = "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
                    085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00";
        assert!(verify_ed25519_hex(&[0x72], sig2, pk2));
        assert!(!verify_ed25519_hex(&[0x73], sig2, pk2));

        // RFC 8032 §7.1 TEST 3 (2-byte 0xaf82)
        let pk3 = "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025";
        let sig3 = "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
                    18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a";
        assert!(verify_ed25519_hex(&[0xaf, 0x82], sig3, pk3));

        // Non-canonical S >= L rejected
        let bad_s = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
                     ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        assert!(!verify_ed25519_hex(b"", bad_s, pk1));
    }

    #[test]
    fn ed25519_verifies_real_signed_tarkh_catalog_and_rejects_tamper() {
        let json_bytes = std::fs::read("../catalog/tarkh-catalog-v2.json")
            .expect("catalog/tarkh-catalog-v2.json must exist");
        let sig_hex = std::fs::read_to_string("../catalog/tarkh-catalog-v2.sig")
            .expect("catalog/tarkh-catalog-v2.sig must exist");
        let pub_hex = std::fs::read_to_string("../catalog/tarkh-catalog-v2.pub")
            .expect("catalog/tarkh-catalog-v2.pub must exist");

        assert!(verify_ed25519_hex(&json_bytes, sig_hex.trim(), pub_hex.trim()));

        let mut tampered = json_bytes.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0x01;
        assert!(!verify_ed25519_hex(&tampered, sig_hex.trim(), pub_hex.trim()));
    }
}
