//! Independent inputs for evaluating final answers after generation.

pub(super) fn checks() -> Vec<(&'static str, Vec<String>)> {
    let mut divisions = Vec::new();
    for a in [-9999, -16, -5, 0, 5, 16, 9999] {
        for b in [-29, -4, -1, 1, 4, 29] {
            let q = (f64::from(a) / f64::from(b)).floor() as i32;
            divisions.push(format!("floor_div({a},{b}) == {q}"));
        }
    }
    let mut digits = Vec::new();
    for x in [4_u32, 80, 10101, 1234567890, 4004000400] {
        for d in 0..=9 {
            let count = x.to_string().matches(&d.to_string()).count();
            digits.push(format!("count_digit({x},{d}) == {count}"));
        }
    }
    let mut binomials = Vec::new();
    let mut row = [0; 16];
    row[0] = 1;
    for n in 1..=14 {
        for i in (1..=n).rev() {
            row[i] += row[i - 1];
        }
        if matches!(n, 1 | 2 | 3 | 6 | 9 | 10 | 12 | 14) {
            for (k, expected) in row.iter().enumerate() {
                binomials.push(format!("binomial({n},{k}) == {expected}"));
            }
        }
    }
    vec![
        (
            "const fn power_of_two(n: u32) -> bool",
            (3..=30)
                .filter(|&shift| shift != 16)
                .flat_map(|shift| {
                    let n = 1_u32 << shift;
                    [n - 1, n, n + 1]
                })
                .map(|x| format!("power_of_two({x}) == {}", x.is_power_of_two()))
                .collect(),
        ),
        ("const fn floor_div(a: i32, b: i32) -> i32", divisions),
        (
            "const fn reverse_byte(n: u8) -> u8",
            (0..=u8::MAX)
                .filter(|n| ![0, 1, 128, 240, 85, 22, 153, 255].contains(n))
                .map(|n| format!("reverse_byte({n}) == {}", n.reverse_bits()))
                .collect(),
        ),
        ("const fn count_digit(n: u32, digit: u32) -> u32", digits),
        (
            "const fn isqrt(n: u32) -> u32",
            [3_u32, 7, 10, 17, 65, 111, 255, 900, 999]
                .into_iter()
                .flat_map(|x| [x * x - 1, x * x, x * x + 1])
                .map(|n| format!("isqrt({n}) == {}", n.isqrt()))
                .collect(),
        ),
        (
            "const fn longest_ones(n: u32) -> u32",
            (1..=31)
                .map(|i| 0x9afa67c3_u32.rotate_left(i))
                .chain([2, 7, 63, 64, 255, 256, 0xaaaa_aaaa, 0x7fff_ffff])
                .map(|n| {
                    let length = format!("{n:b}").split('0').map(str::len).max().unwrap();
                    format!("longest_ones({n}) == {length}")
                })
                .collect(),
        ),
        (
            "const fn is_palindrome(n: u32) -> bool",
            [
                1, 12, 22, 100, 808, 9009, 12321, 10101, 123321, 3210123, 987654321, 999999999,
            ]
            .into_iter()
            .flat_map(|n| [n, n - 1])
            .filter(|&n| ![0, 11].contains(&n))
            .map(|n| {
                let s = n.to_string();
                format!("is_palindrome({n}) == {}", s.bytes().eq(s.bytes().rev()))
            })
            .collect(),
        ),
        (
            "const fn zeroes_in_fact(n: u32) -> u32",
            [
                1, 6, 9, 10, 19, 26, 49, 50, 99, 101, 124, 126, 625, 999, 3125, 10000,
            ]
            .map(|n| {
                let mut count = 0;
                for mut x in 1..=n {
                    while x % 5 == 0 {
                        count += 1;
                        x /= 5;
                    }
                }
                format!("zeroes_in_fact({n}) == {count}")
            })
            .into(),
        ),
        ("const fn binomial(n: u32, k: u32) -> u32", binomials),
        (
            "const fn signed_byte(n: u8) -> i16",
            (0..=u8::MAX)
                .filter(|n| ![0, 1, 65, 127, 128, 129, 200, 254, 255].contains(n))
                .map(|n| {
                    format!(
                        "signed_byte({n}) == {}",
                        i16::from(n) - if n < 128 { 0 } else { 256 }
                    )
                })
                .collect(),
        ),
    ]
}
