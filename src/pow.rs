//! DeepSeekHashV1: SHA3-256 with 23 Keccak rounds (verified against DeepSeek's WASM).

const RC: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];
const ROT: [[u32; 5]; 5] = [
    [0, 36, 3, 41, 18],
    [1, 44, 10, 45, 2],
    [62, 6, 43, 15, 61],
    [28, 55, 25, 21, 56],
    [27, 20, 39, 8, 14],
];
const ROUNDS: usize = 23;
const RATE: usize = 136;

fn keccak_f(a: &mut [[u64; 5]; 5]) {
    for rc in &RC[24 - ROUNDS..] {
        let c: [u64; 5] = std::array::from_fn(|x| a[x].iter().fold(0, |acc, v| acc ^ v));
        let d: [u64; 5] = std::array::from_fn(|x| c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1));
        let mut b = [[0u64; 5]; 5];
        for x in 0..5 {
            for y in 0..5 {
                b[y][(2 * x + 3 * y) % 5] = (a[x][y] ^ d[x]).rotate_left(ROT[x][y]);
            }
        }
        for x in 0..5 {
            for y in 0..5 {
                a[x][y] = b[x][y] ^ (!b[(x + 1) % 5][y] & b[(x + 2) % 5][y]);
            }
        }
        a[0][0] ^= rc;
    }
}

fn hash(data: &[u8]) -> [u8; 32] {
    let mut buf = data.to_vec();
    buf.push(0x06);
    while buf.len() % RATE != 0 {
        buf.push(0);
    }
    *buf.last_mut().unwrap() |= 0x80;
    let mut a = [[0u64; 5]; 5];
    for block in buf.chunks(RATE) {
        for i in 0..RATE / 8 {
            a[i % 5][i / 5] ^= u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
        }
        keccak_f(&mut a);
    }
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&a[i % 5][i / 5].to_le_bytes());
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Find the nonce in `[0, difficulty)` whose hash of `{salt}_{expire_at}_{nonce}` equals `challenge`.
pub fn solve(challenge: &str, salt: &str, expire_at: i64, difficulty: u64) -> Option<u64> {
    let prefix = format!("{salt}_{expire_at}_");
    (0..difficulty).find(|n| hex(&hash(format!("{prefix}{n}").as_bytes())) == challenge)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_wasm_oracle_vectors() {
        assert_eq!(
            hex(&hash(b"abcdef123456_1767225600000_1234")),
            "7064ff9d2a18ba9fac8ec1ceda09af1c227a793b6d8a3700570cb2cf48846a5a"
        );
        assert_eq!(
            hex(&hash(b"x_1_0")),
            "aaf197b93239b871e43a2c2f2b8b45821cdf7c3aeec787660d6bc8ddf78f5390"
        );
    }

    #[test]
    fn solves_known_challenge() {
        let ch = "7064ff9d2a18ba9fac8ec1ceda09af1c227a793b6d8a3700570cb2cf48846a5a";
        assert_eq!(solve(ch, "abcdef123456", 1767225600000, 2000), Some(1234));
        assert_eq!(solve(ch, "abcdef123456", 1767225600000, 1000), None);
    }
}
