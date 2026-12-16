//! Pure-Rust in-place `i32` SA-IS (Nong–Zhang–Chan / Mori `sais-lite`) for
//! DjVu BZZ Burrows–Wheeler Transform construction.
//!
//! Computes the exact suffix array of a BZZ block whose last byte is a unique
//! strictly-smallest sentinel in O(n) time and ~4 bytes/input byte of working
//! memory, with zero `unsafe` code and zero C FFI.

trait Symbol: Copy + Eq + Ord {
    fn idx(self) -> usize;
}

impl Symbol for u8 {
    #[inline(always)]
    fn idx(self) -> usize {
        self as usize
    }
}

impl Symbol for i32 {
    #[inline(always)]
    fn idx(self) -> usize {
        self as usize
    }
}

/// Compute the suffix array of `block` where `block[len - 1]` is treated as a
/// unique sentinel strictly smaller than every byte `0..=255`.
///
/// The returned `Vec<u32>` has length `block.len()`, with `sa[0] == len - 1`
/// whenever `len >= 1`.
pub(crate) fn suffix_array_bwt(block: &[u8]) -> Vec<u32> {
    let len = block.len();
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![0];
    }

    // Payload is block[..len - 1]; the unique smallest sentinel at len - 1 is
    // strictly smaller than all payload bytes, so it is always first in SA and
    // payload suffix ordering matches standard SA-IS with virtual EOF at n.
    let n = len - 1;
    let mut sa = vec![0i32; n];
    let mut scratch = vec![0i32; 512];
    sais_slice(&block[..n], &mut sa, 256, &mut scratch);

    let mut out = Vec::with_capacity(len);
    out.push(n as u32);
    out.extend(sa.into_iter().map(|v| v as u32));
    out
}

fn sais_slice<S: Symbol>(t: &[S], sa: &mut [i32], k: usize, scratch: &mut Vec<i32>) {
    let n = t.len();
    if n <= 2 {
        sort_tiny(t, sa);
        return;
    }

    let m = stage1_sort_lms(t, sa, k, scratch);
    if m > 1 {
        stage2_recurse_lms(t, sa, m, scratch);
    }
    stage3_induce_final(t, sa, m, k, scratch);
}

#[inline]
fn sort_tiny<S: Symbol>(t: &[S], sa: &mut [i32]) {
    match t.len() {
        0 => {}
        1 => sa[0] = 0,
        2 => {
            let first_smaller = t[0] < t[1];
            sa[0] = i32::from(!first_smaller);
            sa[1] = i32::from(first_smaller);
        }
        _ => unreachable!(),
    }
}

fn ensure_scratch(scratch: &mut Vec<i32>, k: usize) {
    let needed = k * 2;
    if scratch.len() < needed {
        scratch.resize(needed, 0);
    }
}

fn count_symbols<S: Symbol>(t: &[S], counts: &mut [i32]) {
    counts.fill(0);
    for &c in t {
        counts[c.idx()] += 1;
    }
}

fn fill_buckets(counts: &[i32], bkt: &mut [i32], end: bool) {
    let mut sum = 0i32;
    for (c, b) in counts.iter().zip(bkt.iter_mut()) {
        if end {
            sum += *c;
            *b = sum;
        } else {
            *b = sum;
            sum += *c;
        }
    }
}

fn stage1_sort_lms<S: Symbol>(t: &[S], sa: &mut [i32], k: usize, scratch: &mut Vec<i32>) -> usize {
    let n = t.len();
    sa[..n].fill(0);
    ensure_scratch(scratch, k);

    let (counts, bkt) = scratch[..k * 2].split_at_mut(k);
    count_symbols(t, counts);
    fill_buckets(counts, bkt, true);
    scatter_initial_lms(t, sa, bkt);

    fill_buckets(counts, bkt, false);
    induce_lms_l(t, sa, bkt);

    fill_buckets(counts, bkt, true);
    induce_lms_s(t, sa, bkt);

    compact_positive(sa, n)
}

fn scatter_initial_lms<S: Symbol>(t: &[S], sa: &mut [i32], bkt: &mut [i32]) {
    let n = t.len();
    let mut is_s = false;
    for i in (0..n - 1).rev() {
        let next_is_s = t[i] < t[i + 1] || (t[i] == t[i + 1] && is_s);
        if is_s && !next_is_s {
            let p = i + 1;
            let c = t[p].idx();
            bkt[c] -= 1;
            sa[bkt[c] as usize] = p as i32;
        }
        is_s = next_is_s;
    }
}

fn induce_lms_l<S: Symbol>(t: &[S], sa: &mut [i32], bkt: &mut [i32]) {
    let n = t.len();
    place_l_entry(t, sa, bkt, n - 1);
    for i in 0..n {
        let v = sa[i];
        if v > 0 {
            sa[i] = 0;
            let j = (v - 1) as usize;
            if j > 0 {
                place_l_entry(t, sa, bkt, j);
            }
        } else if v < 0 {
            sa[i] = !v;
        }
    }
}

#[inline(always)]
fn place_l_entry<S: Symbol>(t: &[S], sa: &mut [i32], bkt: &mut [i32], j: usize) {
    let c1 = t[j];
    let val = if j > 0 && t[j - 1] < c1 {
        !(j as i32)
    } else {
        j as i32
    };
    let idx = c1.idx();
    sa[bkt[idx] as usize] = val;
    bkt[idx] += 1;
}

fn induce_lms_s<S: Symbol>(t: &[S], sa: &mut [i32], bkt: &mut [i32]) {
    let n = t.len();
    for i in (0..n).rev() {
        let v = sa[i];
        if v > 0 {
            sa[i] = 0;
            let j = (v - 1) as usize;
            if j > 0 {
                place_s_entry(t, sa, bkt, j);
            }
        } else if v < 0 {
            sa[i] = !v;
        }
    }
}

#[inline(always)]
fn place_s_entry<S: Symbol>(t: &[S], sa: &mut [i32], bkt: &mut [i32], j: usize) {
    let c1 = t[j];
    let val = if j > 0 && t[j - 1] > c1 {
        !(j as i32)
    } else {
        j as i32
    };
    let idx = c1.idx();
    bkt[idx] -= 1;
    sa[bkt[idx] as usize] = val;
}

fn compact_positive(sa: &mut [i32], n: usize) -> usize {
    let mut m = 0usize;
    for i in 0..n {
        let v = sa[i];
        if v > 0 {
            sa[m] = v;
            m += 1;
        }
    }
    m
}

fn stage2_recurse_lms<S: Symbol>(t: &[S], sa: &mut [i32], m: usize, scratch: &mut Vec<i32>) {
    let n = t.len();
    sa[m..n].fill(0);
    store_lms_lengths(t, sa, m);
    let name_count = assign_lms_names(t, sa, m);
    compact_reduced_string(sa, m, n);

    if name_count < m {
        let (sa1, s1) = sa[..n].split_at_mut(n - m);
        sais_slice(s1, &mut sa1[..m], name_count, scratch);
    } else {
        invert_unique_names(sa, m, n);
    }

    collect_lms_positions(t, sa, n);
    remap_lms_positions(sa, m, n);
}

fn store_lms_lengths<S: Symbol>(t: &[S], sa: &mut [i32], m: usize) {
    let n = t.len();
    let mut is_s = false;
    let mut last_lms = n;
    for i in (0..n - 1).rev() {
        let next_is_s = t[i] < t[i + 1] || (t[i] == t[i + 1] && is_s);
        if is_s && !next_is_s {
            let p = i + 1;
            let lms_len = if last_lms == n {
                n - p
            } else {
                last_lms - p + 1
            };
            sa[m + (p >> 1)] = lms_len as i32;
            last_lms = p;
        }
        is_s = next_is_s;
    }
}

fn assign_lms_names<S: Symbol>(t: &[S], sa: &mut [i32], m: usize) -> usize {
    let mut name = 0i32;
    let mut prev_pos = t.len();
    let mut prev_len = 0usize;
    for i in 0..m {
        let pos = sa[i] as usize;
        let len = sa[m + (pos >> 1)] as usize;
        if !lms_substrings_equal(t, prev_pos, prev_len, pos, len) {
            name += 1;
            prev_pos = pos;
            prev_len = len;
        }
        sa[m + (pos >> 1)] = name;
    }
    name as usize
}

#[inline]
fn lms_substrings_equal<S: Symbol>(
    t: &[S],
    p1: usize,
    len1: usize,
    p2: usize,
    len2: usize,
) -> bool {
    let n = t.len();
    if p1 == n || len1 != len2 {
        return false;
    }
    if p1 + len1 == n || p2 + len2 == n {
        return false;
    }
    t[p1..p1 + len1] == t[p2..p2 + len2]
}

fn compact_reduced_string(sa: &mut [i32], m: usize, n: usize) {
    let mut dst = n;
    for i in (m..n).rev() {
        let v = sa[i];
        if v > 0 {
            dst -= 1;
            sa[dst] = v - 1;
        }
    }
    debug_assert_eq!(dst, n - m);
}

fn invert_unique_names(sa: &mut [i32], m: usize, n: usize) {
    let s1_base = n - m;
    for i in 0..m {
        let rank = sa[s1_base + i] as usize;
        sa[rank] = i as i32;
    }
}

fn collect_lms_positions<S: Symbol>(t: &[S], sa: &mut [i32], n: usize) {
    let mut dst = n;
    let mut is_s = false;
    for i in (0..n - 1).rev() {
        let next_is_s = t[i] < t[i + 1] || (t[i] == t[i + 1] && is_s);
        if is_s && !next_is_s {
            dst -= 1;
            sa[dst] = (i + 1) as i32;
        }
        is_s = next_is_s;
    }
}

fn remap_lms_positions(sa: &mut [i32], m: usize, n: usize) {
    let lms_base = n - m;
    for i in 0..m {
        let idx = sa[i] as usize;
        sa[i] = sa[lms_base + idx];
    }
}

fn stage3_induce_final<S: Symbol>(
    t: &[S],
    sa: &mut [i32],
    m: usize,
    k: usize,
    scratch: &mut Vec<i32>,
) {
    let n = t.len();
    sa[m..n].fill(0);
    ensure_scratch(scratch, k);

    let (counts, bkt) = scratch[..k * 2].split_at_mut(k);
    count_symbols(t, counts);
    fill_buckets(counts, bkt, true);
    scatter_sorted_lms(t, sa, m, bkt);

    fill_buckets(counts, bkt, false);
    induce_final_l(t, sa, bkt);

    fill_buckets(counts, bkt, true);
    induce_final_s(t, sa, bkt);
}

fn scatter_sorted_lms<S: Symbol>(t: &[S], sa: &mut [i32], m: usize, bkt: &mut [i32]) {
    for i in (0..m).rev() {
        let p = sa[i];
        sa[i] = 0;
        let c = t[p as usize].idx();
        bkt[c] -= 1;
        sa[bkt[c] as usize] = p;
    }
}

fn induce_final_l<S: Symbol>(t: &[S], sa: &mut [i32], bkt: &mut [i32]) {
    let n = t.len();
    place_l_entry(t, sa, bkt, n - 1);
    for i in 0..n {
        let v = sa[i];
        if v > 0 {
            sa[i] = !v;
            place_l_entry(t, sa, bkt, (v - 1) as usize);
        } else if v < 0 {
            sa[i] = !v;
        }
    }
}

fn induce_final_s<S: Symbol>(t: &[S], sa: &mut [i32], bkt: &mut [i32]) {
    let n = t.len();
    for i in (0..n).rev() {
        let v = sa[i];
        if v > 0 {
            place_s_entry(t, sa, bkt, (v - 1) as usize);
        } else if v < 0 {
            sa[i] = !v;
        }
    }
}
