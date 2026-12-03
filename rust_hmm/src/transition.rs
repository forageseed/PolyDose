use std::collections::HashMap;

pub struct Model {
    pub haps: usize,
    pub ploidy: usize,
    pub states: Vec<usize>,
    group_members: Vec<usize>,
    state_groups: Vec<usize>,
    state_offsets: Vec<usize>,
    inv_degrees: Vec<f64>,
}

/// Visit multisets in the same lexicographic order as Python combinations_with_replacement.
fn multisets(haps: usize, copies: usize, mut visit: impl FnMut(&[usize])) {
    let mut row = vec![0; copies];
    loop {
        visit(&row);
        let Some(i) = row.iter().rposition(|&value| value + 1 < haps) else {
            break;
        };
        let next = row[i] + 1;
        row[i..].fill(next);
    }
}

impl Model {
    pub fn new(haps: usize, ploidy: usize) -> Self {
        let mut groups = HashMap::new();
        multisets(haps, ploidy - 1, |row| {
            let idx = groups.len();
            groups.insert(row.to_vec(), idx);
        });
        let mut group_members = vec![0; groups.len() * haps];
        let mut state_offsets = vec![0];
        let mut state_groups = Vec::new();
        let mut states = Vec::new();
        let mut inv_degrees = Vec::new();
        let mut remainder = vec![0; ploidy - 1];
        multisets(haps, ploidy, |row| {
            let state = inv_degrees.len();
            states.extend_from_slice(row);
            let mut unique = 0;
            for (i, &hap) in row.iter().enumerate() {
                if i > 0 && hap == row[i - 1] {
                    continue;
                }
                unique += 1;
                remainder[..i].copy_from_slice(&row[..i]);
                remainder[i..].copy_from_slice(&row[i + 1..]);
                let group = groups[&remainder];
                group_members[group * haps + hap] = state;
                state_groups.push(group);
            }
            state_offsets.push(state_groups.len());
            let degree = unique * (haps - 1);
            inv_degrees.push(if degree > 0 { f64::from(1.0f32 / degree as f32) } else { 1.0 });
        });
        Self { haps, ploidy, states, group_members, state_groups, state_offsets, inv_degrees }
    }

    pub fn len(&self) -> usize {
        self.inv_degrees.len()
    }

    pub fn groups(&self) -> usize {
        self.group_members.len() / self.haps
    }

    /// A pair of distinct states is a single-copy neighbor iff it shares a unique
    /// (P-1)-copy remainder. Sum each remainder's group once, then remove self.
    pub fn transition(
        &self,
        values: &[f32],
        out: &mut [f32],
        weighted: &mut [f64],
        margins: &mut [f64],
        rho: f32,
        unif: f32,
        forward: bool,
    ) {
        if rho == 0.0 || self.len() == 1 {
            out.copy_from_slice(values);
            return;
        }
        let total: f64 = values.iter().map(|&x| f64::from(x)).sum();
        let switching = f64::from(rho);
        let same = 1.0 - switching;
        let neighbor = switching * (1.0 - f64::from(unif));
        let jump = switching * f64::from(unif) * total / self.len() as f64;
        if neighbor == 0.0 {
            for (answer, &x) in out.iter_mut().zip(values) {
                *answer = (same * f64::from(x) + jump) as f32;
            }
            return;
        }
        if forward {
            for ((w, &v), &degree) in weighted.iter_mut().zip(values).zip(&self.inv_degrees) {
                *w = f64::from(v) * degree;
            }
            for (margin, group) in margins.iter_mut().zip(self.group_members.chunks_exact(self.haps)) {
                *margin = group.iter().map(|&state| weighted[state]).sum();
            }
        } else {
            for (margin, group) in margins.iter_mut().zip(self.group_members.chunks_exact(self.haps)) {
                *margin = group.iter().map(|&state| f64::from(values[state])).sum();
            }
        }
        for (state, ((answer, &value), offsets)) in out
            .iter_mut()
            .zip(values)
            .zip(self.state_offsets.windows(2))
            .enumerate()
        {
            let groups = &self.state_groups[offsets[0]..offsets[1]];
            let group_sum: f64 = groups.iter().map(|&idx| margins[idx]).sum();
            let value = f64::from(value);
            let self_value = if forward { weighted[state] } else { value };
            let mut adjacent = (group_sum - self_value * groups.len() as f64).max(0.0);
            if !forward {
                adjacent *= self.inv_degrees[state];
            }
            *answer = (same * value + neighbor * adjacent + jump) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Model;

    #[test]
    fn factored_transition_matches_unique_neighborhood() {
        for (haps, ploidy) in [(1, 4), (3, 1), (5, 4), (4, 6)] {
            let model = Model::new(haps, ploidy);
            let n = model.len();
            let rows = model.states.chunks_exact(ploidy).collect::<Vec<_>>();
            let mut explicit = vec![vec![0.0; n]; n];
            for (row, current) in rows.iter().enumerate() {
                let mut neighbor = std::collections::BTreeSet::new();
                for i in 0..ploidy {
                    for h in 0..haps {
                        if h == current[i] {
                            continue;
                        }
                        let mut moved = current.to_vec();
                        moved[i] = h;
                        moved.sort_unstable();
                        neighbor.insert(rows.binary_search(&moved.as_slice()).unwrap());
                    }
                }
                if neighbor.is_empty() {
                    explicit[row][row] = 1.0;
                } else {
                    let w = 1.0f32 / neighbor.len() as f32;
                    for dst in neighbor {
                        explicit[row][dst] = w;
                    }
                }
            }
            let x = (0..n).map(|i| 1.0 / (i + 1) as f32).collect::<Vec<_>>();
            let mut out = vec![0.0; n];
            let mut weighted = vec![0.0; n];
            let mut margins = vec![0.0; model.groups()];
            for forward in [false, true] {
                model.transition(&x, &mut out, &mut weighted, &mut margins, 1.0, 0.0, forward);
                for dst in 0..n {
                    let want: f32 = x.iter().enumerate().map(|(src, &v)| {
                        v * if forward { explicit[src][dst] } else { explicit[dst][src] }
                    }).sum();
                    assert!((out[dst] - want).abs() < 2e-6);
                }
            }
        }
    }
}
