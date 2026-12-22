//! Independent expectations on inputs disjoint from the practical benchmark.
pub(super) fn checks() -> Vec<(&'static str, Vec<String>)> {
    let mut pages = Vec::new();
    for n in [0_u32, 1, 6, 29, 30, u32::MAX - 1, u32::MAX] {
        for size in [0, 3, 6, 29, u32::MAX - 1] {
            if n == 0 && size == 0 {
                continue;
            }
            let count = if size == 0 { 0 } else { n.div_ceil(size) };
            pages.push(format!("page_count({n},{size}) == {count}"));
        }
    }

    let mut clock = Vec::new();
    for minute in [0_i32, 7, 720, 1439] {
        for delta in [-9999, -2880, -1441, -2, 60, 1439, 1440, 9999] {
            let shifted = (minute + delta).rem_euclid(24 * 60);
            clock.push(format!("clock_shift({minute},{delta}) == {shifted}"));
        }
    }

    let mut meetings = Vec::new();
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    let shared = (a..b).any(|slot| (c..d).contains(&slot));
                    meetings.push(format!("overlaps({a},{b},{c},{d}) == {shared}"));
                }
            }
        }
    }

    let parking = [
        1, 13, 17, 30, 44, 47, 74, 76, 105, 106, 195, 196, 224, 227, 255, 256, 1439,
    ]
    .map(|minutes| {
        let blocks = (15..minutes).step_by(30).take(8).count();
        format!("parking_fee({minutes}) == {}", blocks * 125)
    });

    let hex = (0..=u8::MAX)
        .filter(|b| ![47, 48, 57, 58, 65, 70, 71, 97, 102, 255].contains(b))
        .map(|b| {
            let value = char::from(b).to_digit(16).map_or(-1, |n| n as i32);
            format!("hex_value({b}) == {value}")
        });

    let mut calendar = Vec::new();
    let ordinal = |y: u32| y * 365 + y / 4 - y / 100 + y / 400;
    for year in [4, 100, 400, 1600, 1800, 1999, 2100, 2400, 9998] {
        let feb = ordinal(year) - ordinal(year - 1) - 337;
        let days = [0, 31, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 0];
        for (month, n) in days.into_iter().enumerate() {
            calendar.push(format!("days_in_month({year},{month}) == {n}"));
        }
    }

    let retries = [4_u32, 5, 10, 12, 16, 24, 31, 33, 64, 1000, u32::MAX - 1].map(|n| {
        let delay = 250_u32
            .saturating_mul(2_u32.saturating_pow(n - 1))
            .min(30000);
        format!("retry_wait({n}) == {delay}")
    });
    let statuses = [
        1, 98, 101, 199, 200, 299, 300, 399, 400, 499, 501, 598, 601, 999, 65534,
    ]
    .map(|n| {
        let class = (1..=5)
            .find(|k| (k * 100..k * 100 + 100).contains(&n))
            .unwrap_or(0);
        format!("http_class({n}) == {class}")
    });

    let mut circles = Vec::new();
    for x in [-50000, -12, 5, 0, 46341] {
        for y in [50000, -5, 12, 1] {
            // All squared integer distances in this domain fit exactly in f64.
            let distance = (f64::from(x).powi(2) + f64::from(y).powi(2)).sqrt();
            for r in [-50000, 0, 13, 46341, 50000] {
                circles.push(format!(
                    "in_circle({x},{y},{r}) == {}",
                    distance <= f64::from(r)
                ));
            }
        }
    }

    let mut windows = Vec::new();
    for offset in [0, 1, 9, u32::MAX - 1] {
        for length in [0, 1, 9, u32::MAX] {
            for cap in [1, 9, u32::MAX - 1, u32::MAX] {
                let fits = offset.checked_add(length).is_some_and(|end| end <= cap);
                windows.push(format!("fits_window({offset},{length},{cap}) == {fits}"));
            }
        }
    }

    vec![
        (
            "const fn page_count(items: u32, per_page: u32) -> u32",
            pages,
        ),
        (
            "const fn clock_shift(minute: i32, delta: i32) -> i32",
            clock,
        ),
        (
            "const fn overlaps(start_a: u32, end_a: u32, start_b: u32, end_b: u32) -> bool",
            meetings,
        ),
        ("const fn parking_fee(minutes: u32) -> u32", parking.into()),
        ("const fn hex_value(byte: u8) -> i32", hex.collect()),
        (
            "const fn days_in_month(year: u32, month: u32) -> u32",
            calendar,
        ),
        ("const fn retry_wait(retry: u32) -> u32", retries.into()),
        ("const fn http_class(status: u16) -> u16", statuses.into()),
        (
            "const fn in_circle(x: i32, y: i32, radius: i32) -> bool",
            circles,
        ),
        (
            "const fn fits_window(offset: u32, length: u32, capacity: u32) -> bool",
            windows,
        ),
    ]
}
