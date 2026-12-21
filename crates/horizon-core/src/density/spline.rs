use super::*;
use horizon_simd::{CpuWisdom, F32, Isa, Simd, U32, Wisdom};
use std::collections::HashMap;

const INLINE_COORDINATES: usize = 8;
const LINEAR_SCAN_LIMIT: usize = 16;
const SIMD_STACK_DEPTH: usize = 4;
const SCALAR_STACK_DEPTH: usize = 8;
const MAX_SIMD_LANES: usize = 16;
const EMPTY_BUFFER: Option<Vec<f32>> = None;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplineError {
    EmptyPoints,
    NestingTooDeep,
    MissingCoordinate,
}
impl std::fmt::Display for SplineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::EmptyPoints => "a multipoint spline requires at least one point",
            Self::NestingTooDeep => "spline nesting exceeds 256 levels",
            Self::MissingCoordinate => "spline coordinate has no density sampler",
        })
    }
}
impl std::error::Error for SplineError {}

#[derive(Clone, Debug)]
pub struct SplinePoint<C = usize> {
    pub location: f32,
    pub value: CubicSpline<C>,
    pub derivative: f32,
}
#[derive(Clone, Debug)]
pub struct MultipointSpline<C = usize> {
    pub(super) coordinate: C,
    pub(super) points: Vec<SplinePoint<C>>,
    pub(super) depth: usize,
}
/// An immutable spline definition. Coordinate indices are resolved against a
/// sampler table at compilation. Point order is retained, including NaNs and
/// equal locations; codec ordering constraints belong to serialized definitions.
#[derive(Clone, Debug)]
pub enum CubicSpline<C = usize> {
    Constant(f32),
    Multipoint(Arc<MultipointSpline<C>>),
}
impl<C: Copy> CubicSpline<C> {
    pub fn multipoint(coordinate: C, points: Vec<SplinePoint<C>>) -> Result<Self, SplineError> {
        let depth = points
            .iter()
            .map(|p| match &p.value {
                Self::Constant(_) => 0,
                Self::Multipoint(node) => node.depth,
            })
            .max()
            .ok_or(SplineError::EmptyPoints)?
            + 1;
        if depth > 256 {
            return Err(SplineError::NestingTooDeep);
        }
        Ok(Self::Multipoint(Arc::new(MultipointSpline {
            coordinate,
            points,
            depth,
        })))
    }
    #[cfg(test)]
    fn sample(
        &self,
        coordinate: &mut impl FnMut(C) -> Result<f32, SampleError>,
    ) -> Result<f32, SampleError> {
        let node = match self {
            Self::Constant(value) => return Ok(*value),
            Self::Multipoint(node) => node,
        };
        let input = coordinate(node.coordinate)?;
        if input.is_nan() {
            return Ok(f32::NAN);
        }
        let len = node.points.len();
        let first = if input <= node.points[0].location {
            0
        } else if input >= node.points[len - 1].location {
            len
        } else if len == 1 {
            return Err(SampleError::InvalidSplineInterval);
        } else {
            (1..len - 1)
                .find(|&i| input < node.points[i].location)
                .unwrap_or(len - 1)
        };
        if first == 0 || first == node.points.len() {
            let endpoint = if first == 0 { 0 } else { first - 1 };
            let point = &node.points[endpoint];
            let value = point.value.sample(coordinate)?;
            return Ok(if point.derivative == 0.0 {
                value
            } else {
                value + point.derivative * (input - point.location)
            });
        }
        let left = &node.points[first - 1];
        let right = &node.points[first];
        let width = right.location - left.location;
        let alpha = (input - left.location) / width;
        let left_value = left.value.sample(coordinate)?;
        let right_value = right.value.sample(coordinate)?;
        let left_correction = left.derivative * width - (right_value - left_value);
        let right_correction = -right.derivative * width + (right_value - left_value);
        let linear = left_value + alpha * (right_value - left_value);
        let correction = left_correction + alpha * (right_correction - left_correction);
        Ok(linear + (alpha * (1.0 - alpha)) * correction)
    }
    /// Vanilla's conservative range analysis, with coordinate ranges supplied
    /// by the enclosing graph. Child ranges are evaluated in reference order.
    pub fn range(
        &self,
        coordinate: &mut impl FnMut(C) -> Interval,
    ) -> Result<Interval, IntervalError> {
        self.try_range(&mut |id| Ok(coordinate(id)))
    }
    /// Fallible coordinate range lookup, preserving early returns and error order.
    pub fn try_range<E: From<IntervalError>>(
        &self,
        coordinate: &mut impl FnMut(C) -> Result<Interval, E>,
    ) -> Result<Interval, E> {
        use super::arithmetic::{java_max, java_min};
        let node = match self {
            Self::Constant(value) => return Interval::exact(*value).map_err(E::from),
            Self::Multipoint(node) => node,
        };
        let input = coordinate(node.coordinate)?;
        if input.is_nai() {
            return Ok(input);
        }
        let mut minimum = f32::INFINITY;
        let mut maximum = f32::NEG_INFINITY;
        let first = &node.points[0];
        let last = node.points.last().unwrap();
        let extend = |point: &SplinePoint<C>, input: f32, value: f32| {
            if point.derivative == 0.0 {
                value
            } else {
                value + point.derivative * (input - point.location)
            }
        };
        if input.min() < first.location {
            let value = first.value.try_range(coordinate)?;
            let low = extend(first, input.min(), value.min());
            let high = extend(first, input.min(), value.max());
            minimum = java_min(minimum, java_min(low, high));
            maximum = java_max(maximum, java_max(low, high));
        }
        if input.max() > last.location {
            let value = last.value.try_range(coordinate)?;
            let low = extend(last, input.max(), value.min());
            let high = extend(last, input.max(), value.max());
            minimum = java_min(minimum, java_min(low, high));
            maximum = java_max(maximum, java_max(low, high));
        }
        let ranges = node
            .points
            .iter()
            .map(|point| point.value.try_range(coordinate))
            .collect::<Result<Vec<_>, _>>()?;
        for range in &ranges {
            minimum = java_min(minimum, range.min());
            maximum = java_max(maximum, range.max());
        }
        for (points, ranges) in node.points.windows(2).zip(ranges.windows(2)) {
            let width = points[1].location - points[0].location;
            let left = ranges[0];
            let right = ranges[1];
            let derivative_left = points[0].derivative;
            let derivative_right = points[1].derivative;
            if derivative_left == 0.0 && derivative_right == 0.0 {
                continue;
            }
            let tangent_left = derivative_left * width;
            let tangent_right = derivative_right * width;
            let value_min = java_min(left.min(), right.min());
            let value_max = java_max(left.max(), right.max());
            let low_left = tangent_left - right.max() + left.min();
            let high_left = tangent_left - right.min() + left.max();
            let low_right = -tangent_right + right.min() - left.max();
            let high_right = -tangent_right + right.max() - left.min();
            minimum = java_min(minimum, value_min + 0.25 * java_min(low_left, low_right));
            maximum = java_max(maximum, value_max + 0.25 * java_max(high_left, high_right));
        }
        Interval::new(minimum, maximum).map_err(E::from)
    }
    pub(super) fn coordinates_mut(&mut self) -> Vec<&mut C> {
        match self {
            Self::Constant(_) => Vec::new(),
            Self::Multipoint(node) => {
                let node = Arc::make_mut(node);
                let mut coordinates = vec![&mut node.coordinate];
                for point in &mut node.points {
                    coordinates.extend(point.value.coordinates_mut());
                }
                coordinates
            }
        }
    }
    pub(super) fn try_map_coordinates<D: Copy, E>(
        &self,
        map: &mut impl FnMut(C) -> Result<D, E>,
    ) -> Result<CubicSpline<D>, E> {
        Ok(match self {
            Self::Constant(value) => CubicSpline::Constant(*value),
            Self::Multipoint(node) => {
                let coordinate = map(node.coordinate)?;
                let points = node
                    .points
                    .iter()
                    .map(|point| {
                        Ok(SplinePoint {
                            location: point.location,
                            value: point.value.try_map_coordinates(map)?,
                            derivative: point.derivative,
                        })
                    })
                    .collect::<Result<Vec<_>, E>>()?;
                CubicSpline::Multipoint(Arc::new(MultipointSpline {
                    coordinate,
                    points,
                    depth: node.depth,
                }))
            }
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum CompiledChild {
    Constant(f32),
    Node(u32),
}

#[derive(Clone, Copy, Debug)]
struct CompiledNode {
    coordinate: u32,
    start: u32,
    len: u32,
    /// `true` iff every knot location is non-NaN and `locations[i - 1] <= locations[i]`.
    sorted: bool,
    /// `true` iff `sorted && len <= LINEAR_SCAN_LIMIT`.
    linear_scan: bool,
    /// Index into `CompiledSpline::leaf_tables` when `linear_scan && len >= 2` and every child is
    /// `CompiledChild::Constant(_)`; `u16::MAX` otherwise.
    leaf_table: u16,
}

#[derive(Clone, Copy, Debug)]
struct ConstantLeafTable {
    locations: [f32; LINEAR_SCAN_LIMIT],
    derivatives: [f32; LINEAR_SCAN_LIMIT],
    values: [f32; LINEAR_SCAN_LIMIT],
}

#[derive(Clone, Debug)]
struct CompiledSpline {
    root: CompiledChild,
    invalid_singleton: bool,
    nodes: Box<[CompiledNode]>,
    locations: Box<[f32]>,
    derivatives: Box<[f32]>,
    children: Box<[CompiledChild]>,
    leaf_tables: Box<[ConstantLeafTable]>,
}

#[derive(Default)]
struct CompiledSplineBuilder {
    nodes: Vec<CompiledNode>,
    locations: Vec<f32>,
    derivatives: Vec<f32>,
    children: Vec<CompiledChild>,
    leaf_tables: Vec<ConstantLeafTable>,
    ids: HashMap<usize, usize>,
    seen_nodes: HashMap<usize, u32>,
    coordinates: Vec<Arc<dyn DensitySampler>>,
}

impl CompiledSplineBuilder {
    fn compile(
        &mut self,
        spline: &CubicSpline,
        inputs: &[Arc<dyn DensitySampler>],
        depth: usize,
    ) -> Result<CompiledChild, SplineError> {
        let node = match spline {
            CubicSpline::Constant(value) => return Ok(CompiledChild::Constant(*value)),
            CubicSpline::Multipoint(node) => node,
        };
        if node.points.is_empty() {
            return Err(SplineError::EmptyPoints);
        }
        if depth >= 256 || depth.saturating_add(node.depth) > 256 {
            return Err(SplineError::NestingTooDeep);
        }
        let key = Arc::as_ptr(node) as usize;
        if let Some(&existing) = self.seen_nodes.get(&key) {
            return Ok(CompiledChild::Node(existing));
        }
        let coordinate = if let Some(&index) = self.ids.get(&node.coordinate) {
            index
        } else {
            let input = inputs
                .get(node.coordinate)
                .ok_or(SplineError::MissingCoordinate)?;
            let index = self.coordinates.len();
            self.coordinates.push(Arc::clone(input));
            self.ids.insert(node.coordinate, index);
            index
        };
        let node_index =
            u32::try_from(self.nodes.len()).expect("compiled spline node count exceeds u32::MAX");
        let start_usize = self.locations.len();
        let start =
            u32::try_from(start_usize).expect("compiled spline point count exceeds u32::MAX");
        let len = u32::try_from(node.points.len())
            .expect("compiled spline node point count exceeds u32::MAX");
        let coord_u32 =
            u32::try_from(coordinate).expect("compiled spline coordinate count exceeds u32::MAX");

        let mut sorted = true;
        let mut prev_loc = f32::NEG_INFINITY;
        self.locations.reserve(node.points.len());
        self.derivatives.reserve(node.points.len());
        self.children.reserve(node.points.len());
        for (i, point) in node.points.iter().enumerate() {
            let loc = point.location;
            if loc.is_nan() || (i > 0 && prev_loc > loc) {
                sorted = false;
            }
            prev_loc = loc;
            self.locations.push(loc);
            self.derivatives.push(point.derivative);
            self.children.push(CompiledChild::Constant(0.0));
        }
        let linear_scan = sorted && node.points.len() <= LINEAR_SCAN_LIMIT;
        self.nodes.push(CompiledNode {
            coordinate: coord_u32,
            start,
            len,
            sorted,
            linear_scan,
            leaf_table: u16::MAX,
        });
        let mut all_const = true;
        for (offset, point) in node.points.iter().enumerate() {
            let child = self.compile(&point.value, inputs, depth + 1)?;
            if !matches!(child, CompiledChild::Constant(_)) {
                all_const = false;
            }
            self.children[start_usize + offset] = child;
        }
        if linear_scan
            && all_const
            && node.points.len() >= 2
            && self.leaf_tables.len() < u16::MAX as usize
        {
            let mut table = ConstantLeafTable {
                locations: [0.0; LINEAR_SCAN_LIMIT],
                derivatives: [0.0; LINEAR_SCAN_LIMIT],
                values: [0.0; LINEAR_SCAN_LIMIT],
            };
            for i in 0..node.points.len() {
                table.locations[i] = self.locations[start_usize + i];
                table.derivatives[i] = self.derivatives[start_usize + i];
                if let CompiledChild::Constant(v) = self.children[start_usize + i] {
                    table.values[i] = v;
                }
            }
            let table_idx = self.leaf_tables.len() as u16;
            self.leaf_tables.push(table);
            self.nodes[node_index as usize].leaf_table = table_idx;
        }
        self.seen_nodes.insert(key, node_index);
        Ok(CompiledChild::Node(node_index))
    }

    fn finish(self, root: CompiledChild) -> (CompiledSpline, Box<[Arc<dyn DensitySampler>]>) {
        (
            CompiledSpline {
                root,
                invalid_singleton: self
                    .nodes
                    .iter()
                    .any(|n| n.len == 1 && self.locations[n.start as usize].is_nan()),
                nodes: self.nodes.into_boxed_slice(),
                locations: self.locations.into_boxed_slice(),
                derivatives: self.derivatives.into_boxed_slice(),
                children: self.children.into_boxed_slice(),
                leaf_tables: self.leaf_tables.into_boxed_slice(),
            },
            self.coordinates.into_boxed_slice(),
        )
    }
}

#[inline(always)]
fn find_interval(locations: &[f32], input: f32, _linear_scan: bool) -> usize {
    debug_assert!(!input.is_nan());
    let last = locations.len() - 1;
    if input <= locations[0] {
        return 0;
    }
    if input >= locations[last] {
        return locations.len();
    }
    // Early-exit scalar scan preserves vanilla encounter-order semantics for both sorted and
    // unsorted knots and prevents LLVM from tail-folding into microcoded `vmaskmovps` loads
    // inside AVX2 thunks.
    let mut i = 1_usize;
    while i < last {
        if input < locations[i] {
            return i;
        }
        i += 1;
    }
    last
}

/// Exact non-FMA IEEE-754 cubic Hermite interpolation matching `CubicSpline::sample`.
#[inline(always)]
fn hermite_scalar(
    alpha: f32,
    width: f32,
    left_value: f32,
    right_value: f32,
    left_deriv: f32,
    right_deriv: f32,
) -> f32 {
    let delta = right_value - left_value;
    let left_correction = left_deriv * width - delta;
    let right_correction = -right_deriv * width + delta;
    let linear = left_value + alpha * delta;
    let correction = left_correction + alpha * (right_correction - left_correction);
    linear + (alpha * (1.0 - alpha)) * correction
}

/// Exact non-FMA IEEE-754 cubic Hermite interpolation in `F32<S>` for arbitrary vector children.
#[inline(always)]
fn hermite_simd<S: Simd>(
    s: S,
    alpha: F32<S>,
    width: F32<S>,
    left_value: F32<S>,
    right_value: F32<S>,
    left_deriv: F32<S>,
    right_deriv: F32<S>,
) -> F32<S> {
    let one = F32::splat(s, 1.0);
    let delta = right_value - left_value;
    let left_correction = left_deriv * width - delta;
    let right_correction = (-right_deriv) * width + delta;
    let linear = left_value + alpha * delta;
    let correction = left_correction + alpha * (right_correction - left_correction);
    linear + (alpha * (one - alpha)) * correction
}

/// Exact non-FMA IEEE-754 cubic Hermite interpolation when both endpoints are scalar constants:
/// precomputes `delta`, `left_correction`, `right_correction`, and their difference in scalar `f32`
/// (bit-identical to per-lane computation) before broadcasting into `F32<S>`.
#[inline(always)]
fn hermite_const_simd<S: Simd>(
    s: S,
    alpha: F32<S>,
    width: f32,
    left_value: f32,
    right_value: f32,
    left_deriv: f32,
    right_deriv: f32,
) -> F32<S> {
    let delta = right_value - left_value;
    let left_correction = left_deriv * width - delta;
    let right_correction = -right_deriv * width + delta;
    let corr_delta = right_correction - left_correction;
    let one = F32::splat(s, 1.0);
    let linear = F32::splat(s, left_value) + alpha * F32::splat(s, delta);
    let correction = F32::splat(s, left_correction) + alpha * F32::splat(s, corr_delta);
    linear + (alpha * (one - alpha)) * correction
}

/// Branchless SIMD evaluator for any sorted 2-point constant-leaf node (zero LUT lookups, works on
/// every SIMD ISA including SSE2/SSE4.1/WASM128).
#[inline(always)]
fn eval_const_leaf_2<S: Simd>(s: S, input: F32<S>, table: &ConstantLeafTable) -> F32<S> {
    let loc0 = table.locations[0];
    let loc1 = table.locations[1];
    let v_loc0 = F32::splat(s, loc0);
    let v_loc1 = F32::splat(s, loc1);
    let is_left = input.le(v_loc0);
    let is_right = if loc1 > loc0 {
        input.ge(v_loc1)
    } else {
        !is_left & input.ge(v_loc1)
    };
    let is_nan = !input.eq(input);

    let width = loc1 - loc0;
    let alpha = (input - v_loc0) / F32::splat(s, width);
    let interior = hermite_const_simd(
        s,
        alpha,
        width,
        table.values[0],
        table.values[1],
        table.derivatives[0],
        table.derivatives[1],
    );

    let d0 = table.derivatives[0];
    let left_end = if d0 == 0.0 {
        F32::splat(s, table.values[0])
    } else {
        F32::splat(s, table.values[0]) + F32::splat(s, d0) * (input - v_loc0)
    };
    let d1 = table.derivatives[1];
    let right_end = if d1 == 0.0 {
        F32::splat(s, table.values[1])
    } else {
        F32::splat(s, table.values[1]) + F32::splat(s, d1) * (input - v_loc1)
    };

    let res = is_left.select(left_end, interior);
    let res = is_right.select(right_end, res);
    is_nan.select(F32::splat(s, f32::NAN), res)
}

#[inline(always)]
fn eval_const_leaf_scalar(input: f32, len: usize, table: &ConstantLeafTable) -> f32 {
    if input.is_nan() {
        return f32::NAN;
    }
    let locations = &table.locations[..len];
    let first = find_interval(locations, input, true);
    if first == 0 || first == len {
        let ep = if first == 0 { 0 } else { len - 1 };
        let d = table.derivatives[ep];
        let v = table.values[ep];
        return if d == 0.0 {
            v
        } else {
            v + d * (input - locations[ep])
        };
    }
    let left_loc = locations[first - 1];
    let right_loc = locations[first];
    let width = right_loc - left_loc;
    let alpha = (input - left_loc) / width;
    hermite_scalar(
        alpha,
        width,
        table.values[first - 1],
        table.values[first],
        table.derivatives[first - 1],
        table.derivatives[first],
    )
}

/// Hardware-LUT16 SIMD evaluator for divergent constant-leaf nodes (`sorted && 2 <= len <= 16`,
/// all children `Constant`, gated on `S::HAS_FAST_LUT16`).
#[inline(always)]
fn eval_const_leaf_lut16<S: Simd>(
    s: S,
    input: F32<S>,
    len: usize,
    table: &ConstantLeafTable,
) -> F32<S> {
    let last = len - 1;
    let loc0 = table.locations[0];
    let loc_last = table.locations[last];
    let v_loc0 = F32::splat(s, loc0);
    let v_loc_last = F32::splat(s, loc_last);

    let is_left = input.le(v_loc0);
    let is_right = if loc_last > loc0 {
        input.ge(v_loc_last)
    } else {
        !is_left & input.ge(v_loc_last)
    };
    let is_nan = !input.eq(input);

    // For every interior lane (`loc0 < x < loc_last`), `left_idx` equals the count of interior
    // knots `1..last` with `x >= loc[i]`, guaranteeing `0 <= left_idx <= len - 2` and
    // `1 <= right_idx <= len - 1`.
    let mut left_idx = U32::splat(s, 0);
    for &loc in &table.locations[1..last] {
        left_idx = left_idx.add_mask(input.ge(F32::splat(s, loc)));
    }
    let right_idx = left_idx + U32::splat(s, 1);

    // Prepare one 16-entry LUT at a time so peak vector register usage stays minimal.
    let loc_lut = s.prepare_lut16_f32(&table.locations);
    let left_loc = F32::lookup_lut16_u32(s, &loc_lut, left_idx);
    let right_loc = F32::lookup_lut16_u32(s, &loc_lut, right_idx);
    let width = right_loc - left_loc;
    let alpha = (input - left_loc) / width;

    let val_lut = s.prepare_lut16_f32(&table.values);
    let left_val = F32::lookup_lut16_u32(s, &val_lut, left_idx);
    let right_val = F32::lookup_lut16_u32(s, &val_lut, right_idx);

    let deriv_lut = s.prepare_lut16_f32(&table.derivatives);
    let left_deriv = F32::lookup_lut16_u32(s, &deriv_lut, left_idx);
    let right_deriv = F32::lookup_lut16_u32(s, &deriv_lut, right_idx);

    let interior = hermite_simd(
        s,
        alpha,
        width,
        left_val,
        right_val,
        left_deriv,
        right_deriv,
    );

    let d0 = table.derivatives[0];
    let left_end = if d0 == 0.0 {
        F32::splat(s, table.values[0])
    } else {
        F32::splat(s, table.values[0]) + F32::splat(s, d0) * (input - v_loc0)
    };
    let d_last = table.derivatives[last];
    let right_end = if d_last == 0.0 {
        F32::splat(s, table.values[last])
    } else {
        F32::splat(s, table.values[last]) + F32::splat(s, d_last) * (input - v_loc_last)
    };

    let res = is_left.select(left_end, interior);
    let res = is_right.select(right_end, res);
    is_nan.select(F32::splat(s, f32::NAN), res)
}

#[derive(Clone, Copy)]
enum ScalarFrame {
    Endpoint {
        addend: f32,
    },
    WaitLeft {
        right_child: CompiledChild,
        alpha: f32,
        width: f32,
        left_deriv: f32,
        right_deriv: f32,
    },
    WaitRight {
        left_value: f32,
        alpha: f32,
        width: f32,
        left_deriv: f32,
        right_deriv: f32,
    },
}

struct SimdFrame<S: Simd> {
    kind: SimdFrameKind<S>,
}

impl<S: Simd> Copy for SimdFrame<S> {}

impl<S: Simd> Clone for SimdFrame<S> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

enum SimdFrameKind<S: Simd> {
    Endpoint {
        addend: F32<S>,
    },
    WaitLeft {
        right_child: CompiledChild,
        alpha: F32<S>,
        width: f32,
        left_deriv: f32,
        right_deriv: f32,
    },
    WaitRight {
        left_value: F32<S>,
        alpha: F32<S>,
        width: f32,
        left_deriv: f32,
        right_deriv: f32,
    },
}

impl<S: Simd> Copy for SimdFrameKind<S> {}

impl<S: Simd> Clone for SimdFrameKind<S> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Clone, Copy)]
struct NeededTail<'a> {
    mask: &'a [u64],
    size_y: usize,
    valid_y_mask: u64,
    start_col: usize,
    first_col_bits: u64,
}

horizon_simd::kernel! {
    fn eval_volume_infallible_isa<'a, S: Simd>(
        s: S,
        spline: &'a CompiledSpline,
        root: u32,
        slices: &'a [&'a [f32]],
        output: &'a mut [f32],
        start_index: usize,
    ) {
        spline.eval_volume_simd_inner(s, root, slices, output, start_index);
    }
}

horizon_simd::kernel! {
    fn eval_needed_infallible_isa<'a, S: Simd>(
        s: S,
        spline: &'a CompiledSpline,
        root: u32,
        slices: &'a [&'a [f32]],
        output: &'a mut [f32],
        tail: NeededTail<'a>,
    ) {
        spline.eval_needed_simd_inner(s, root, slices, output, tail);
    }
}

/// Builds a representative depth-4 spline + 11-point constant leaf for FFTW3-style CPU wisdom
/// calibration without re-entering `Wisdom` statics.
fn build_calibration_spline() -> CompiledSpline {
    let pt = |location: f32, derivative: f32, value: CubicSpline| SplinePoint {
        location,
        value,
        derivative,
    };
    let cpt = |location: f32, derivative: f32, value: f32| {
        pt(location, derivative, CubicSpline::Constant(value))
    };
    let leaf = CubicSpline::multipoint(
        3,
        vec![
            cpt(-0.75, 0.4, -0.35),
            cpt(-0.2, 0.0, 0.05),
            cpt(0.15, -0.0, 0.42),
            cpt(0.6, -0.5, 0.95),
        ],
    )
    .unwrap();
    let mid = CubicSpline::multipoint(
        2,
        vec![
            cpt(-0.9, 0.25, -0.5),
            pt(-0.3, 0.0, leaf.clone()),
            pt(0.25, 0.75, leaf),
            cpt(0.8, -0.2, 1.2),
        ],
    )
    .unwrap();
    let erosion = CubicSpline::multipoint(
        1,
        vec![
            pt(-0.85, 0.0, mid.clone()),
            cpt(-0.4, 0.3, 0.1),
            pt(0.0, -0.25, mid.clone()),
            cpt(0.45, 0.0, -0.15),
            pt(0.9, 0.6, mid),
        ],
    )
    .unwrap();
    let root = CubicSpline::multipoint(
        0,
        vec![
            cpt(-1.1, 0.0, -0.8),
            cpt(-0.85, 0.15, -0.45),
            cpt(-0.6, 0.0, -0.15),
            pt(-0.35, 0.4, erosion.clone()),
            cpt(-0.15, 0.0, 0.02),
            pt(0.05, -0.3, erosion.clone()),
            cpt(0.25, 0.5, 0.3),
            pt(0.45, 0.0, erosion),
            cpt(0.65, -0.2, 0.6),
            cpt(0.85, 0.35, 0.9),
            cpt(1.05, -0.45, 1.15),
        ],
    )
    .unwrap();
    let dummy: Vec<Arc<dyn DensitySampler>> = (0..4)
        .map(|_| Arc::new(ConstantSampler(0.0)) as Arc<dyn DensitySampler>)
        .collect();
    let mut builder = CompiledSplineBuilder::default();
    let compiled_root = builder.compile(&root, &dummy, 0).unwrap();
    builder.finish(compiled_root).0
}

fn calibrate_spline_volume(len: usize, reps: usize) -> CpuWisdom {
    let spline = build_calibration_spline();
    let CompiledChild::Node(root) = spline.root else {
        return CpuWisdom {
            winner: Isa::detect_hardware(),
            timings: Vec::new(),
            forced: false,
        };
    };
    // Coherent smooth coordinates + a mixed/divergent coordinate set matching real worldgen grids.
    let mut c0_coh = vec![0.0_f32; len];
    let mut c1_coh = vec![0.0_f32; len];
    let mut c2_coh = vec![0.0_f32; len];
    let mut c3_coh = vec![0.0_f32; len];
    let mut c0_mix = vec![0.0_f32; len];
    let mut c1_mix = vec![0.0_f32; len];
    let mut c2_mix = vec![0.0_f32; len];
    let mut c3_mix = vec![0.0_f32; len];
    for i in 0..len {
        let t = (i as f32) / (len.max(1) as f32);
        c0_coh[i] = 0.06 + 0.16 * t;
        c1_coh[i] = -0.35 + 0.30 * t;
        c2_coh[i] = -0.25 + 0.40 * t;
        c3_coh[i] = -0.15 + 0.25 * t;
        // Mixed: stays inside deep interior branches while crossing knot boundaries every ~8 cells.
        let phase = (i / 8) & 1;
        let fine = ((i % 8) as f32) * 0.02;
        c0_mix[i] = if phase == 0 {
            0.06 + fine
        } else {
            -0.34 + fine
        };
        c1_mix[i] = -0.38 + 0.78 * (((i * 3 + 1) % 16) as f32 / 16.0);
        c2_mix[i] = -0.28 + 0.52 * (((i * 5 + 2) % 16) as f32 / 16.0);
        c3_mix[i] = -0.70 + 1.25 * (((i * 7 + 3) % 16) as f32 / 16.0);
    }
    let coh_slices: [&[f32]; 4] = [&c0_coh, &c1_coh, &c2_coh, &c3_coh];
    let mix_slices: [&[f32]; 4] = [&c0_mix, &c1_mix, &c2_mix, &c3_mix];
    let mut out = vec![0.0_f32; len];

    horizon_simd::select_best_isa(|isa| {
        for _ in 0..reps {
            eval_volume_infallible_isa(isa, &spline, root, &coh_slices, &mut out, 0);
            std::hint::black_box(out[0]);
            eval_volume_infallible_isa(isa, &spline, root, &mix_slices, &mut out, 0);
            std::hint::black_box(out[len - 1]);
        }
    })
}

/// Calibrated on `[5, 1, 5]` (24-element post-lazy volumes) so wide ISAs (e.g. 16-wide AVX-512)
/// never regress small or partially divergent column grids.
static SPLINE_WISDOM_SMALL: Wisdom = Wisdom::new(|| calibrate_spline_volume(24, 24));

/// Calibrated on `[16, 1, 16]` (256-element volumes) for full-chunk and 3D spline sweeps.
static SPLINE_WISDOM_LARGE: Wisdom = Wisdom::new(|| calibrate_spline_volume(256, 4));

#[inline]
fn clamp_isa_width(isa: Isa, max_lanes: usize) -> Isa {
    if isa.f32_lanes() <= max_lanes {
        return isa;
    }
    if max_lanes >= 8 && Isa::Avx2.is_supported() {
        return Isa::Avx2;
    }
    if max_lanes >= 4 {
        if Isa::Sse41.is_supported() {
            return Isa::Sse41;
        }
        if Isa::Sse2.is_supported() {
            return Isa::Sse2;
        }
        if Isa::Neon.is_supported() {
            return Isa::Neon;
        }
        if Isa::Wasm128.is_supported() {
            return Isa::Wasm128;
        }
    }
    Isa::Scalar
}

#[inline]
fn select_spline_isa(len: usize) -> Isa {
    let wisdom = if len < 64 {
        SPLINE_WISDOM_SMALL.get()
    } else {
        SPLINE_WISDOM_LARGE.get()
    };
    if wisdom.forced {
        wisdom.winner
    } else {
        clamp_isa_width(wisdom.winner, len)
    }
}

impl CompiledSpline {
    fn eval_node<F>(&self, mut node_index: u32, coordinate: &mut F) -> Result<f32, SampleError>
    where
        F: FnMut(usize) -> Result<f32, SampleError>,
    {
        loop {
            let node = self.nodes[node_index as usize];
            let input = coordinate(node.coordinate as usize)?;
            let start = node.start as usize;
            let len = node.len as usize;
            let locations = &self.locations[start..start + len];
            if input.is_nan() {
                return Ok(f32::NAN);
            }
            if len == 1 && locations[0].is_nan() {
                return Err(SampleError::InvalidSplineInterval);
            }
            let first = find_interval(locations, input, node.linear_scan);
            if first == 0 || first == len {
                let endpoint = if first == 0 { 0 } else { first - 1 };
                let idx = start + endpoint;
                let derivative = self.derivatives[idx];
                match self.children[idx] {
                    CompiledChild::Constant(value) => {
                        return Ok(if derivative == 0.0 {
                            value
                        } else {
                            value + derivative * (input - locations[endpoint])
                        });
                    }
                    CompiledChild::Node(child) if derivative == 0.0 => {
                        node_index = child;
                        continue;
                    }
                    CompiledChild::Node(child) => {
                        let value = self.eval_node(child, coordinate)?;
                        return Ok(value + derivative * (input - locations[endpoint]));
                    }
                }
            }
            let left_idx = start + first - 1;
            let right_idx = start + first;
            let left_loc = locations[first - 1];
            let right_loc = locations[first];
            let width = right_loc - left_loc;
            let alpha = (input - left_loc) / width;
            let left_value = match self.children[left_idx] {
                CompiledChild::Constant(value) => value,
                CompiledChild::Node(child) => self.eval_node(child, coordinate)?,
            };
            let right_value = match self.children[right_idx] {
                CompiledChild::Constant(value) => value,
                CompiledChild::Node(child) => self.eval_node(child, coordinate)?,
            };
            return Ok(hermite_scalar(
                alpha,
                width,
                left_value,
                right_value,
                self.derivatives[left_idx],
                self.derivatives[right_idx],
            ));
        }
    }

    #[cold]
    fn eval_node_infallible(&self, mut node_index: u32, coords: &[f32]) -> f32 {
        loop {
            let node = self.nodes[node_index as usize];
            let input = coords[node.coordinate as usize];
            let start = node.start as usize;
            let len = node.len as usize;
            let locations = &self.locations[start..start + len];
            if input.is_nan() {
                return f32::NAN;
            }
            let first = find_interval(locations, input, node.linear_scan);
            if first == 0 || first == len {
                let endpoint = if first == 0 { 0 } else { first - 1 };
                let idx = start + endpoint;
                let derivative = self.derivatives[idx];
                match self.children[idx] {
                    CompiledChild::Constant(value) => {
                        return if derivative == 0.0 {
                            value
                        } else {
                            value + derivative * (input - locations[endpoint])
                        };
                    }
                    CompiledChild::Node(child) if derivative == 0.0 => {
                        node_index = child;
                        continue;
                    }
                    CompiledChild::Node(child) => {
                        let value = self.eval_node_infallible(child, coords);
                        return value + derivative * (input - locations[endpoint]);
                    }
                }
            }
            let left_idx = start + first - 1;
            let right_idx = start + first;
            let left_loc = locations[first - 1];
            let right_loc = locations[first];
            let width = right_loc - left_loc;
            let alpha = (input - left_loc) / width;
            let left_value = match self.children[left_idx] {
                CompiledChild::Constant(value) => value,
                CompiledChild::Node(child) => self.eval_node_infallible(child, coords),
            };
            let right_value = match self.children[right_idx] {
                CompiledChild::Constant(value) => value,
                CompiledChild::Node(child) => self.eval_node_infallible(child, coords),
            };
            return hermite_scalar(
                alpha,
                width,
                left_value,
                right_value,
                self.derivatives[left_idx],
                self.derivatives[right_idx],
            );
        }
    }

    /// Non-recursive inline scalar evaluator for depths `<= SCALAR_STACK_DEPTH` (8), avoiding
    /// out-of-line recursive calls, `vzeroupper` transitions, and eager coordinate copies inside
    /// SIMD target-feature thunks.
    #[inline(always)]
    fn eval_node_infallible_inline(
        &self,
        mut node_index: u32,
        slices: &[&[f32]],
        cell: usize,
        stack: &mut [ScalarFrame; SCALAR_STACK_DEPTH],
    ) -> f32 {
        let mut sp = 0_usize;
        'eval: loop {
            let mut value = loop {
                let node = self.nodes[node_index as usize];
                let input = slices[node.coordinate as usize][cell];
                let start = node.start as usize;
                let len = node.len as usize;
                let locations = &self.locations[start..start + len];
                if input.is_nan() {
                    break f32::NAN;
                }
                let first = find_interval(locations, input, node.linear_scan);
                if first == 0 || first == len {
                    let endpoint = if first == 0 { 0 } else { first - 1 };
                    let idx = start + endpoint;
                    let derivative = self.derivatives[idx];
                    match self.children[idx] {
                        CompiledChild::Constant(v) => {
                            break if derivative == 0.0 {
                                v
                            } else {
                                v + derivative * (input - locations[endpoint])
                            };
                        }
                        CompiledChild::Node(child) if derivative == 0.0 => {
                            node_index = child;
                            continue;
                        }
                        CompiledChild::Node(child) => {
                            let addend = derivative * (input - locations[endpoint]);
                            if sp < SCALAR_STACK_DEPTH {
                                stack[sp] = ScalarFrame::Endpoint { addend };
                                sp += 1;
                                node_index = child;
                                continue;
                            }
                            break self.eval_node_infallible_cell(child, slices, cell) + addend;
                        }
                    }
                }
                let left_idx = start + first - 1;
                let right_idx = start + first;
                let left_loc = locations[first - 1];
                let right_loc = locations[first];
                let width = right_loc - left_loc;
                let alpha = (input - left_loc) / width;
                let left_deriv = self.derivatives[left_idx];
                let right_deriv = self.derivatives[right_idx];
                match (self.children[left_idx], self.children[right_idx]) {
                    (CompiledChild::Constant(lv), CompiledChild::Constant(rv)) => {
                        break hermite_scalar(alpha, width, lv, rv, left_deriv, right_deriv);
                    }
                    (CompiledChild::Constant(lv), CompiledChild::Node(rc)) => {
                        if sp < SCALAR_STACK_DEPTH {
                            stack[sp] = ScalarFrame::WaitRight {
                                left_value: lv,
                                alpha,
                                width,
                                left_deriv,
                                right_deriv,
                            };
                            sp += 1;
                            node_index = rc;
                            continue;
                        }
                        let rv = self.eval_node_infallible_cell(rc, slices, cell);
                        break hermite_scalar(alpha, width, lv, rv, left_deriv, right_deriv);
                    }
                    (CompiledChild::Node(lc), right_child) => {
                        if sp < SCALAR_STACK_DEPTH {
                            stack[sp] = ScalarFrame::WaitLeft {
                                right_child,
                                alpha,
                                width,
                                left_deriv,
                                right_deriv,
                            };
                            sp += 1;
                            node_index = lc;
                            continue;
                        }
                        let lv = self.eval_node_infallible_cell(lc, slices, cell);
                        let rv = match right_child {
                            CompiledChild::Constant(v) => v,
                            CompiledChild::Node(rc) => {
                                self.eval_node_infallible_cell(rc, slices, cell)
                            }
                        };
                        break hermite_scalar(alpha, width, lv, rv, left_deriv, right_deriv);
                    }
                }
            };

            while sp > 0 {
                sp -= 1;
                match stack[sp] {
                    ScalarFrame::Endpoint { addend } => {
                        value += addend;
                    }
                    ScalarFrame::WaitLeft {
                        right_child,
                        alpha,
                        width,
                        left_deriv,
                        right_deriv,
                    } => match right_child {
                        CompiledChild::Constant(rv) => {
                            value =
                                hermite_scalar(alpha, width, value, rv, left_deriv, right_deriv);
                        }
                        CompiledChild::Node(rc) => {
                            stack[sp] = ScalarFrame::WaitRight {
                                left_value: value,
                                alpha,
                                width,
                                left_deriv,
                                right_deriv,
                            };
                            sp += 1;
                            node_index = rc;
                            continue 'eval;
                        }
                    },
                    ScalarFrame::WaitRight {
                        left_value,
                        alpha,
                        width,
                        left_deriv,
                        right_deriv,
                    } => {
                        value = hermite_scalar(
                            alpha,
                            width,
                            left_value,
                            value,
                            left_deriv,
                            right_deriv,
                        );
                    }
                }
            }
            return value;
        }
    }

    #[cold]
    fn eval_node_infallible_cell(&self, node_index: u32, slices: &[&[f32]], cell: usize) -> f32 {
        let mut coords = [0.0_f32; INLINE_COORDINATES];
        let count = slices.len();
        for c in 0..count {
            coords[c] = slices[c][cell];
        }
        self.eval_node_infallible(node_index, &coords[..count])
    }

    /// Evaluates `S::F32_LANES` lanes of `node_index` via the inline iterative scalar evaluator
    /// when a non-leaf (or non-LUT16) node diverges across lanes.
    #[inline(always)]
    fn eval_node_scalar_lanes<S: Simd>(
        &self,
        s: S,
        node_index: u32,
        slices: &[&[f32]],
        offset: usize,
        scalar_stack: &mut [ScalarFrame; SCALAR_STACK_DEPTH],
    ) -> F32<S> {
        let mut out = [0.0_f32; MAX_SIMD_LANES];
        let n = S::F32_LANES;
        for lane in 0..n {
            out[lane] =
                self.eval_node_infallible_inline(node_index, slices, offset + lane, scalar_stack);
        }
        F32::load(s, &out[..n])
    }

    /// Cold fallback for spline trees deeper than `SIMD_STACK_DEPTH` (4).
    #[cold]
    fn eval_node_deep_lanes(
        &self,
        node_index: u32,
        slices: &[&[f32]],
        offset: usize,
        n: usize,
    ) -> [f32; MAX_SIMD_LANES] {
        let mut out = [0.0_f32; MAX_SIMD_LANES];
        for lane in 0..n {
            out[lane] = self.eval_node_infallible_cell(node_index, slices, offset + lane);
        }
        out
    }

    /// Iterative SIMD evaluator across arbitrary spline trees (`#[inline(always)]`, zero recursion
    /// so every ISA thunk keeps 100% of its SIMD instructions inlined under `#[target_feature]`).
    #[inline(always)]
    fn eval_node_simd<S: Simd>(
        &self,
        s: S,
        mut node_index: u32,
        slices: &[&[f32]],
        offset: usize,
        simd_stack: &mut [SimdFrame<S>; SIMD_STACK_DEPTH],
        scalar_stack: &mut [ScalarFrame; SCALAR_STACK_DEPTH],
    ) -> F32<S> {
        let n = S::F32_LANES;
        let mut sp = 0_usize;
        'eval: loop {
            let mut value = loop {
                let node = self.nodes[node_index as usize];
                let coord_slice = slices[node.coordinate as usize];
                let chunk = &coord_slice[offset..offset + n];
                let input0 = chunk[0];
                let input = F32::load(s, chunk);
                let start = node.start as usize;
                let len = node.len as usize;
                let locations = &self.locations[start..start + len];

                if !input0.is_nan() {
                    let first = find_interval(locations, input0, node.linear_scan);
                    if first == 0 || first == len {
                        let coherent = if len == 1 {
                            // `invalid_singleton` is false here so `locations[0]` is non-NaN: any
                            // non-NaN lane maps to endpoint 0 regardless of side.
                            input.eq(input).all()
                        } else if first == 0 {
                            input.le(F32::splat(s, locations[0])).all()
                        } else {
                            let loc0 = locations[0];
                            let last_loc = locations[len - 1];
                            if last_loc > loc0 {
                                input.ge(F32::splat(s, last_loc)).all()
                            } else {
                                (input.gt(F32::splat(s, loc0)) & input.ge(F32::splat(s, last_loc)))
                                    .all()
                            }
                        };
                        if coherent {
                            let endpoint = if first == 0 { 0 } else { len - 1 };
                            let idx = start + endpoint;
                            let derivative = self.derivatives[idx];
                            match self.children[idx] {
                                CompiledChild::Constant(v) => {
                                    break if derivative == 0.0 {
                                        F32::splat(s, v)
                                    } else {
                                        F32::splat(s, v)
                                            + F32::splat(s, derivative)
                                                * (input - F32::splat(s, locations[endpoint]))
                                    };
                                }
                                CompiledChild::Node(child) if derivative == 0.0 => {
                                    node_index = child;
                                    continue;
                                }
                                CompiledChild::Node(child) => {
                                    let addend = F32::splat(s, derivative)
                                        * (input - F32::splat(s, locations[endpoint]));
                                    if sp < SIMD_STACK_DEPTH {
                                        simd_stack[sp] = SimdFrame {
                                            kind: SimdFrameKind::Endpoint { addend },
                                        };
                                        sp += 1;
                                        node_index = child;
                                        continue;
                                    }
                                    let tmp = self.eval_node_deep_lanes(child, slices, offset, n);
                                    break F32::load(s, &tmp[..n]) + addend;
                                }
                            }
                        }
                    } else if node.sorted {
                        let left_loc = locations[first - 1];
                        let right_loc = locations[first];
                        // For `left_loc == locations[0]` (including `first == 1` and duplicate
                        // leading knots), `x == left_loc` routes to endpoint 0, so the interior
                        // interval requires strict `input > left_loc`.
                        let lo_ok = if left_loc > locations[0] {
                            input.ge(F32::splat(s, left_loc))
                        } else {
                            input.gt(F32::splat(s, left_loc))
                        };
                        if (lo_ok & input.lt(F32::splat(s, right_loc))).all() {
                            let left_idx = start + first - 1;
                            let right_idx = start + first;
                            let width = right_loc - left_loc;
                            let alpha = (input - F32::splat(s, left_loc)) / F32::splat(s, width);
                            let left_deriv = self.derivatives[left_idx];
                            let right_deriv = self.derivatives[right_idx];
                            match (self.children[left_idx], self.children[right_idx]) {
                                (CompiledChild::Constant(lv), CompiledChild::Constant(rv)) => {
                                    break hermite_const_simd(
                                        s,
                                        alpha,
                                        width,
                                        lv,
                                        rv,
                                        left_deriv,
                                        right_deriv,
                                    );
                                }
                                (CompiledChild::Constant(lv), CompiledChild::Node(rc)) => {
                                    if sp < SIMD_STACK_DEPTH {
                                        simd_stack[sp] = SimdFrame {
                                            kind: SimdFrameKind::WaitRight {
                                                left_value: F32::splat(s, lv),
                                                alpha,
                                                width,
                                                left_deriv,
                                                right_deriv,
                                            },
                                        };
                                        sp += 1;
                                        node_index = rc;
                                        continue;
                                    }
                                    let tmp = self.eval_node_deep_lanes(rc, slices, offset, n);
                                    break hermite_simd(
                                        s,
                                        alpha,
                                        F32::splat(s, width),
                                        F32::splat(s, lv),
                                        F32::load(s, &tmp[..n]),
                                        F32::splat(s, left_deriv),
                                        F32::splat(s, right_deriv),
                                    );
                                }
                                (CompiledChild::Node(lc), right_child) => {
                                    if sp < SIMD_STACK_DEPTH {
                                        simd_stack[sp] = SimdFrame {
                                            kind: SimdFrameKind::WaitLeft {
                                                right_child,
                                                alpha,
                                                width,
                                                left_deriv,
                                                right_deriv,
                                            },
                                        };
                                        sp += 1;
                                        node_index = lc;
                                        continue;
                                    }
                                    let lv_tmp = self.eval_node_deep_lanes(lc, slices, offset, n);
                                    let lv = F32::load(s, &lv_tmp[..n]);
                                    let rv = match right_child {
                                        CompiledChild::Constant(v) => F32::splat(s, v),
                                        CompiledChild::Node(rc) => {
                                            let rv_tmp =
                                                self.eval_node_deep_lanes(rc, slices, offset, n);
                                            F32::load(s, &rv_tmp[..n])
                                        }
                                    };
                                    break hermite_simd(
                                        s,
                                        alpha,
                                        F32::splat(s, width),
                                        lv,
                                        rv,
                                        F32::splat(s, left_deriv),
                                        F32::splat(s, right_deriv),
                                    );
                                }
                            }
                        }
                    }
                }

                // Divergent lanes (or NaN / unsorted interior).
                if node.leaf_table != u16::MAX {
                    let table = &self.leaf_tables[node.leaf_table as usize];
                    if len == 2 {
                        break eval_const_leaf_2(s, input, table);
                    }
                    if S::HAS_FAST_LUT16 {
                        break eval_const_leaf_lut16(s, input, len, table);
                    }
                } else if len == 1
                    && let CompiledChild::Constant(v) = self.children[start]
                {
                    let is_nan = !input.eq(input);
                    let d0 = self.derivatives[start];
                    let base = if d0 == 0.0 {
                        F32::splat(s, v)
                    } else {
                        F32::splat(s, v) + F32::splat(s, d0) * (input - F32::splat(s, locations[0]))
                    };
                    break is_nan.select(F32::splat(s, f32::NAN), base);
                }

                break self.eval_node_scalar_lanes(s, node_index, slices, offset, scalar_stack);
            };

            while sp > 0 {
                sp -= 1;
                match simd_stack[sp].kind {
                    SimdFrameKind::Endpoint { addend } => {
                        value += addend;
                    }
                    SimdFrameKind::WaitLeft {
                        right_child,
                        alpha,
                        width,
                        left_deriv,
                        right_deriv,
                    } => match right_child {
                        CompiledChild::Constant(rv) => {
                            value = hermite_simd(
                                s,
                                alpha,
                                F32::splat(s, width),
                                value,
                                F32::splat(s, rv),
                                F32::splat(s, left_deriv),
                                F32::splat(s, right_deriv),
                            );
                        }
                        CompiledChild::Node(rc) => {
                            simd_stack[sp] = SimdFrame {
                                kind: SimdFrameKind::WaitRight {
                                    left_value: value,
                                    alpha,
                                    width,
                                    left_deriv,
                                    right_deriv,
                                },
                            };
                            sp += 1;
                            node_index = rc;
                            continue 'eval;
                        }
                    },
                    SimdFrameKind::WaitRight {
                        left_value,
                        alpha,
                        width,
                        left_deriv,
                        right_deriv,
                    } => {
                        value = hermite_simd(
                            s,
                            alpha,
                            F32::splat(s, width),
                            left_value,
                            value,
                            F32::splat(s, left_deriv),
                            F32::splat(s, right_deriv),
                        );
                    }
                }
            }
            return value;
        }
    }

    #[inline(always)]
    fn eval_volume_scalar_inline(
        &self,
        root: u32,
        slices: &[&[f32]],
        output: &mut [f32],
        start_index: usize,
    ) {
        let mut scalar_stack = [ScalarFrame::Endpoint { addend: 0.0 }; SCALAR_STACK_DEPTH];
        for (offset, dst) in output.iter_mut().enumerate() {
            *dst = self.eval_node_infallible_inline(
                root,
                slices,
                start_index + offset,
                &mut scalar_stack,
            );
        }
    }

    /// Evaluates one full `S::F32_LANES`-wide chunk of a sorted constant-leaf root node.
    #[inline(always)]
    fn eval_const_leaf_chunk_simd<S: Simd>(
        s: S,
        len: usize,
        table: &ConstantLeafTable,
        ch: &[f32],
        dst: &mut [f32],
    ) {
        let locations = &table.locations[..len];
        let loc0 = locations[0];
        let last_loc = locations[len - 1];
        let input0 = ch[0];
        let input = F32::load(s, ch);
        if !input0.is_nan() {
            let first = find_interval(locations, input0, true);
            if first == 0 {
                if input.le(F32::splat(s, loc0)).all() {
                    let d0 = table.derivatives[0];
                    let v = if d0 == 0.0 {
                        F32::splat(s, table.values[0])
                    } else {
                        F32::splat(s, table.values[0])
                            + F32::splat(s, d0) * (input - F32::splat(s, loc0))
                    };
                    v.store(dst);
                    return;
                }
            } else if first == len {
                let coh = if last_loc > loc0 {
                    input.ge(F32::splat(s, last_loc)).all()
                } else {
                    (input.gt(F32::splat(s, loc0)) & input.ge(F32::splat(s, last_loc))).all()
                };
                if coh {
                    let d_last = table.derivatives[len - 1];
                    let v = if d_last == 0.0 {
                        F32::splat(s, table.values[len - 1])
                    } else {
                        F32::splat(s, table.values[len - 1])
                            + F32::splat(s, d_last) * (input - F32::splat(s, last_loc))
                    };
                    v.store(dst);
                    return;
                }
            } else {
                let left_loc = locations[first - 1];
                let right_loc = locations[first];
                let lo_ok = if left_loc > loc0 {
                    input.ge(F32::splat(s, left_loc))
                } else {
                    input.gt(F32::splat(s, left_loc))
                };
                if (lo_ok & input.lt(F32::splat(s, right_loc))).all() {
                    let width = right_loc - left_loc;
                    let alpha = (input - F32::splat(s, left_loc)) / F32::splat(s, width);
                    hermite_const_simd(
                        s,
                        alpha,
                        width,
                        table.values[first - 1],
                        table.values[first],
                        table.derivatives[first - 1],
                        table.derivatives[first],
                    )
                    .store(dst);
                    return;
                }
            }
        }
        if len == 2 {
            eval_const_leaf_2(s, input, table).store(dst);
        } else if S::HAS_FAST_LUT16 {
            eval_const_leaf_lut16(s, input, len, table).store(dst);
        } else {
            for (slot, &x) in dst.iter_mut().zip(ch) {
                *slot = eval_const_leaf_scalar(x, len, table);
            }
        }
    }

    /// Dedicated zero-stack loop when the spline root itself is a sorted constant-leaf node
    /// (`len >= 2`, `leaf_table != u16::MAX`), using an overlapping final window `[len - n, len)`
    /// to eliminate scalar remainders whenever `output.len() >= n`.
    #[inline(always)]
    fn eval_const_leaf_root_volume_simd<S: Simd>(
        &self,
        s: S,
        node: CompiledNode,
        coord: &[f32],
        output: &mut [f32],
    ) {
        let n = S::F32_LANES;
        let len = node.len as usize;
        let table = &self.leaf_tables[node.leaf_table as usize];
        let mut out_chunks = output.chunks_exact_mut(n);
        let in_chunks = coord.chunks_exact(n);

        for (dst, ch) in (&mut out_chunks).zip(in_chunks) {
            Self::eval_const_leaf_chunk_simd(s, len, table, ch, dst);
        }
        if !output.len().is_multiple_of(n) {
            let tail_start = output.len() - n;
            Self::eval_const_leaf_chunk_simd(
                s,
                len,
                table,
                &coord[tail_start..],
                &mut output[tail_start..],
            );
        }
    }

    #[inline(always)]
    fn eval_volume_simd_inner<S: Simd>(
        &self,
        s: S,
        root: u32,
        slices: &[&[f32]],
        output: &mut [f32],
        start_index: usize,
    ) {
        let n = S::F32_LANES;
        if n == 1 || output.len() < n {
            self.eval_volume_scalar_inline(root, slices, output, start_index);
            return;
        }
        let end = start_index + output.len();
        let root_node = self.nodes[root as usize];
        if root_node.leaf_table != u16::MAX {
            let coord = &slices[root_node.coordinate as usize][start_index..end];
            self.eval_const_leaf_root_volume_simd(s, root_node, coord, output);
            return;
        }

        let count = slices.len();
        let mut trimmed: [&[f32]; INLINE_COORDINATES] = [&[]; INLINE_COORDINATES];
        for c in 0..count {
            trimmed[c] = &slices[c][start_index..end];
        }
        let trimmed = &trimmed[..count];

        let mut simd_stack = [SimdFrame {
            kind: SimdFrameKind::Endpoint {
                addend: F32::splat(s, 0.0),
            },
        }; SIMD_STACK_DEPTH];
        let mut scalar_stack = [ScalarFrame::Endpoint { addend: 0.0 }; SCALAR_STACK_DEPTH];

        let mut offset = 0_usize;
        let mut out_chunks = output.chunks_exact_mut(n);
        for dst in &mut out_chunks {
            self.eval_node_simd(s, root, trimmed, offset, &mut simd_stack, &mut scalar_stack)
                .store(dst);
            offset += n;
        }
        // Finish any trailing `< n` cells with one overlapping SIMD window `[len - n, len)`:
        // evaluation is pure and bit-exact, eliminating scalar tails on `[5, 1, 5]` (24 cells on
        // 16-wide AVX-512) and odd lengths like `[17, 1, 1]`.
        if offset < output.len() {
            let tail_start = output.len() - n;
            self.eval_node_simd(
                s,
                root,
                trimmed,
                tail_start,
                &mut simd_stack,
                &mut scalar_stack,
            )
            .store(&mut output[tail_start..]);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_needed_col_simd<S: Simd>(
        &self,
        s: S,
        root: u32,
        slices: &[&[f32]],
        output: &mut [f32],
        base: usize,
        size_y: usize,
        mut bits: u64,
        simd_stack: &mut [SimdFrame<S>; SIMD_STACK_DEPTH],
        scalar_stack: &mut [ScalarFrame; SCALAR_STACK_DEPTH],
    ) {
        let n = S::F32_LANES;

        while bits != 0 {
            let y = bits.trailing_zeros() as usize;
            if n > 1 {
                let run_len = (!(bits >> y)).trailing_zeros() as usize;
                let run_len = run_len.min(size_y - y);
                if run_len >= n {
                    let run_end = y + run_len;
                    let mut cur = y;
                    while cur + n <= run_end {
                        let idx = base + cur;
                        self.eval_node_simd(s, root, slices, idx, simd_stack, scalar_stack)
                            .store(&mut output[idx..idx + n]);
                        cur += n;
                    }
                    if cur < run_end {
                        let overlap = run_end - n;
                        let idx = base + overlap;
                        self.eval_node_simd(s, root, slices, idx, simd_stack, scalar_stack)
                            .store(&mut output[idx..idx + n]);
                    }
                    let run_mask = if run_len == 64 {
                        u64::MAX
                    } else {
                        ((1_u64 << run_len) - 1) << y
                    };
                    bits &= !run_mask;
                    continue;
                }
            }
            let index = base + y;
            output[index] = self.eval_node_infallible_inline(root, slices, index, scalar_stack);
            bits &= bits - 1;
        }
    }

    #[inline(always)]
    fn eval_needed_simd_inner<S: Simd>(
        &self,
        s: S,
        root: u32,
        slices: &[&[f32]],
        output: &mut [f32],
        tail: NeededTail<'_>,
    ) {
        let mut simd_stack = [SimdFrame {
            kind: SimdFrameKind::Endpoint {
                addend: F32::splat(s, 0.0),
            },
        }; SIMD_STACK_DEPTH];
        let mut scalar_stack = [ScalarFrame::Endpoint { addend: 0.0 }; SCALAR_STACK_DEPTH];

        if tail.first_col_bits != 0 {
            let base = tail.start_col * tail.size_y;
            self.eval_needed_col_simd(
                s,
                root,
                slices,
                output,
                base,
                tail.size_y,
                tail.first_col_bits,
                &mut simd_stack,
                &mut scalar_stack,
            );
        }
        for (offset, &col_mask) in tail.mask[tail.start_col + 1..].iter().enumerate() {
            let bits = col_mask & tail.valid_y_mask;
            if bits == 0 {
                continue;
            }
            let base = (tail.start_col + 1 + offset) * tail.size_y;
            self.eval_needed_col_simd(
                s,
                root,
                slices,
                output,
                base,
                tail.size_y,
                bits,
                &mut simd_stack,
                &mut scalar_stack,
            );
        }
    }

    fn eval_volume_infallible(
        &self,
        root: u32,
        slices: &[&[f32]],
        output: &mut [f32],
        start_index: usize,
    ) {
        if output.len() < 4 {
            self.eval_volume_scalar_inline(root, slices, output, start_index);
            return;
        }
        eval_volume_infallible_isa(
            select_spline_isa(output.len()),
            self,
            root,
            slices,
            output,
            start_index,
        );
    }

    fn eval_needed_infallible(
        &self,
        root: u32,
        slices: &[&[f32]],
        output: &mut [f32],
        tail: NeededTail<'_>,
    ) {
        let wisdom = if output.len() < 64 {
            SPLINE_WISDOM_SMALL.get()
        } else {
            SPLINE_WISDOM_LARGE.get()
        };
        if wisdom.forced {
            eval_needed_infallible_isa(wisdom.winner, self, root, slices, output, tail);
            return;
        }
        if tail.size_y < 4 {
            eval_needed_infallible_isa(Isa::Scalar, self, root, slices, output, tail);
            return;
        }
        // Branchless contiguous-run detection (zero `popcnt`/`lzcnt`): `r4 != 0` iff at least one
        // column has 4 consecutive needed cells, `r8 != 0` for 8, `r16 != 0` for 16.
        let mut any_run4 = 0_u64;
        let mut any_run8 = 0_u64;
        let mut any_run16 = 0_u64;
        let mut accumulate = |b: u64| {
            let r2 = b & (b >> 1);
            let r4 = r2 & (r2 >> 2);
            any_run4 |= r4;
            let r8 = r4 & (r4 >> 4);
            any_run8 |= r8;
            any_run16 |= r8 & (r8 >> 8);
        };
        accumulate(tail.first_col_bits);
        for &col_mask in &tail.mask[tail.start_col + 1..] {
            accumulate(col_mask & tail.valid_y_mask);
        }
        let max_run = if any_run16 != 0 {
            16
        } else if any_run8 != 0 {
            8
        } else if any_run4 != 0 {
            4
        } else {
            1
        };
        let isa = clamp_isa_width(wisdom.winner, max_run);
        eval_needed_infallible_isa(isa, self, root, slices, output, tail);
    }
}

enum BufferSlots {
    Inline([Option<Vec<f32>>; INLINE_COORDINATES]),
    Heap(Vec<Option<Vec<f32>>>),
}

impl BufferSlots {
    fn new(count: usize) -> Self {
        if count <= INLINE_COORDINATES {
            Self::Inline([EMPTY_BUFFER; INLINE_COORDINATES])
        } else {
            let mut slots = Vec::with_capacity(count);
            slots.resize_with(count, Option::default);
            Self::Heap(slots)
        }
    }

    fn as_mut_slice(&mut self) -> &mut [Option<Vec<f32>>] {
        match self {
            Self::Inline(slots) => slots,
            Self::Heap(slots) => slots,
        }
    }

    fn release(self, context: &mut SamplerContext) {
        match self {
            Self::Inline(slots) => context.scratch.extend(slots.into_iter().flatten()),
            Self::Heap(slots) => context.scratch.extend(slots.into_iter().flatten()),
        }
    }
}

#[cold]
#[inline(never)]
fn fill_coordinate(
    slot: &mut Option<Vec<f32>>,
    sampler: &dyn DensitySampler,
    context: &mut SamplerContext,
    volume: DensityVolume,
    needed: Option<&[u64]>,
    index: usize,
) -> Result<f32, SampleError> {
    let mut buffer = context.scratch.pop().unwrap_or_default();
    buffer.resize(volume.size(), 0.0);
    if let Err(error) = sample_with(sampler, context, &mut buffer, volume, needed) {
        context.scratch.push(buffer);
        return Err(error);
    }
    let value = buffer[index];
    *slot = Some(buffer);
    Ok(value)
}

#[derive(Clone, Debug)]
pub struct SplineSampler {
    compiled: CompiledSpline,
    coordinates: Box<[Arc<dyn DensitySampler>]>,
}
impl SplineSampler {
    /// Equal coordinate IDs share evaluation results. Structural function
    /// identity and deduplication are supplied by the density graph compiler.
    pub fn new(
        spline: &CubicSpline,
        inputs: &[Arc<dyn DensitySampler>],
    ) -> Result<Self, SplineError> {
        let mut builder = CompiledSplineBuilder::default();
        let root = builder.compile(spline, inputs, 0)?;
        let (compiled, coordinates) = builder.finish(root);
        Ok(Self {
            compiled,
            coordinates,
        })
    }
    pub fn coordinate_count(&self) -> usize {
        self.coordinates.len()
    }

    fn sample_spline_volume(
        &self,
        context: &mut SamplerContext,
        output: &mut [f32],
        volume: DensityVolume,
        needed: Option<&[u64]>,
    ) -> Result<(), SampleError> {
        check_buffer(output, volume)?;
        let root = match self.compiled.root {
            CompiledChild::Constant(value) => {
                output.fill(value);
                return Ok(());
            }
            CompiledChild::Node(root) => root,
        };
        check_exact_buffer(output, volume)?;
        let mut buffer_slots = BufferSlots::new(self.coordinates.len());
        let result = match needed {
            None => {
                self.sample_unmasked(root, context, output, volume, buffer_slots.as_mut_slice())
            }
            Some(mask) => self.sample_masked(
                root,
                context,
                output,
                volume,
                mask,
                buffer_slots.as_mut_slice(),
            ),
        };
        // Release in coordinate-ID order, also after a later lazy child fails.
        buffer_slots.release(context);
        result
    }

    fn sample_unmasked(
        &self,
        root: u32,
        context: &mut SamplerContext,
        output: &mut [f32],
        volume: DensityVolume,
        slots: &mut [Option<Vec<f32>>],
    ) -> Result<(), SampleError> {
        let coord_count = self.coordinates.len();
        let can_inline = coord_count <= INLINE_COORDINATES && !self.compiled.invalid_singleton;
        let mut loaded = 0_usize;
        // Vanilla's BufferSplineInput samples the first requested
        // coordinate into the output buffer itself and reads its values
        // back from there, so a failure mid-volume leaves the first
        // coordinate's values in the unwritten tail.
        let mut output_coord: Option<usize> = None;
        let mut index = 0_usize;
        while index < output.len() {
            let value = {
                let mut get_coord = |id: usize| -> Result<f32, SampleError> {
                    if Some(id) == output_coord {
                        return Ok(output[index]);
                    }
                    if let Some(buf) = slots[id].as_deref() {
                        return Ok(buf[index]);
                    }
                    if output_coord.is_none() {
                        sample_with(&*self.coordinates[id], context, output, volume, None)?;
                        output_coord = Some(id);
                        loaded += 1;
                        return Ok(output[index]);
                    }
                    let value = fill_coordinate(
                        &mut slots[id],
                        &*self.coordinates[id],
                        context,
                        volume,
                        None,
                        index,
                    )?;
                    loaded += 1;
                    Ok(value)
                };
                self.compiled.eval_node(root, &mut get_coord)?
            };
            output[index] = value;
            index += 1;
            if can_inline && loaded == coord_count {
                break;
            }
        }
        if index < output.len() {
            if let Some(id) = output_coord {
                // Move the aliased coordinate into a slot for the
                // infallible tail; only indices from `index` on are read.
                let mut buffer = context.scratch.pop().unwrap_or_default();
                buffer.resize(volume.size(), 0.0);
                buffer.copy_from_slice(&output[..volume.size()]);
                slots[id] = Some(buffer);
            }
            let mut slices: [&[f32]; INLINE_COORDINATES] = [&[]; INLINE_COORDINATES];
            for (dst, src) in slices[..coord_count].iter_mut().zip(&slots[..coord_count]) {
                *dst = src.as_deref().unwrap();
            }
            self.compiled.eval_volume_infallible(
                root,
                &slices[..coord_count],
                &mut output[index..],
                index,
            );
        }
        Ok(())
    }

    fn sample_masked(
        &self,
        root: u32,
        context: &mut SamplerContext,
        output: &mut [f32],
        volume: DensityVolume,
        mask: &[u64],
        slots: &mut [Option<Vec<f32>>],
    ) -> Result<(), SampleError> {
        let [size_x, size_y, size_z] = volume.sizes();
        let columns = size_x * size_z;
        let active_mask = &mask[..columns];
        let valid_y_mask = u64::MAX >> (64 - size_y);
        let coord_count = self.coordinates.len();
        let can_inline = coord_count <= INLINE_COORDINATES && !self.compiled.invalid_singleton;
        let mut loaded = 0_usize;
        let mut col = 0_usize;
        let mut pending_bits = 0_u64;
        'lazy: while col < columns {
            let mut bits = active_mask[col] & valid_y_mask;
            let base = col * size_y;
            while bits != 0 {
                let y = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let index = base + y;
                let value = self.compiled.eval_node(root, &mut |id| {
                    if let Some(buf) = slots[id].as_deref() {
                        return Ok(buf[index]);
                    }
                    let value = fill_coordinate(
                        &mut slots[id],
                        &*self.coordinates[id],
                        context,
                        volume,
                        Some(mask),
                        index,
                    )?;
                    loaded += 1;
                    Ok(value)
                })?;
                output[index] = value;
                if can_inline && loaded == coord_count {
                    pending_bits = bits;
                    break 'lazy;
                }
            }
            col += 1;
        }
        if col < columns {
            let mut slices: [&[f32]; INLINE_COORDINATES] = [&[]; INLINE_COORDINATES];
            for (dst, src) in slices[..coord_count].iter_mut().zip(&slots[..coord_count]) {
                *dst = src.as_deref().unwrap();
            }
            self.compiled.eval_needed_infallible(
                root,
                &slices[..coord_count],
                output,
                NeededTail {
                    mask: active_mask,
                    size_y,
                    valid_y_mask,
                    start_col: col,
                    first_col_bits: pending_bits,
                },
            );
        }
        Ok(())
    }
}
impl DensitySampler for SplineSampler {
    fn pointwise_inputs(&self) -> Option<Vec<&Arc<dyn DensitySampler>>> {
        Some(self.coordinates.iter().collect())
    }
    fn sample_value(
        &self,
        context: &mut SamplerContext,
        position: [i32; 3],
    ) -> Result<f32, SampleError> {
        let root = match self.compiled.root {
            CompiledChild::Constant(value) => return Ok(value),
            CompiledChild::Node(root) => root,
        };
        if self.coordinates.len() <= INLINE_COORDINATES {
            let mut values = [f32::NAN; INLINE_COORDINATES];
            return self.compiled.eval_node(root, &mut |id| {
                if values[id].is_nan() {
                    values[id] = self.coordinates[id].sample_value(context, position)?;
                }
                Ok(values[id])
            });
        }
        context.with_buffer(self.coordinates.len(), |context, values| {
            values.fill(f32::NAN);
            self.compiled.eval_node(root, &mut |id| {
                if values[id].is_nan() {
                    values[id] = self.coordinates[id].sample_value(context, position)?;
                }
                Ok(values[id])
            })
        })
    }
    fn sample_volume(
        &self,
        context: &mut SamplerContext,
        output: &mut [f32],
        volume: DensityVolume,
    ) -> Result<(), SampleError> {
        self.sample_spline_volume(context, output, volume, None)
    }
    fn sample_needed(
        &self,
        context: &mut SamplerContext,
        output: &mut [f32],
        volume: DensityVolume,
        needed: &[u64],
    ) -> Result<(), SampleError> {
        self.sample_spline_volume(context, output, volume, usable_mask(needed, volume))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{noise::PerlinNoise, random::LegacyRandom};
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    fn pt(location: f32, derivative: f32, value: CubicSpline) -> SplinePoint {
        SplinePoint {
            location,
            value,
            derivative,
        }
    }

    fn cpt(location: f32, derivative: f32, value: f32) -> SplinePoint {
        pt(location, derivative, CubicSpline::Constant(value))
    }

    fn assert_f32_exact(actual: f32, expected: f32, label: &str) {
        if actual.is_nan() && expected.is_nan() {
            return;
        }
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{label}: actual={actual} ({:#010x}) expected={expected} ({:#010x})",
            actual.to_bits(),
            expected.to_bits(),
        );
    }

    fn noise_input(seed: i64, xz_scale: f64, y_scale: f64) -> Arc<dyn DensitySampler> {
        Arc::new(NoiseSampler {
            noise: Arc::new(PerlinNoise::new(&mut LegacyRandom::new(seed))),
            xz_scale,
            y_scale,
        })
    }

    /// Depth-4, 4-coordinate Overworld-style spline exercising constant leaves,
    /// shared `Arc` subtrees, zero / `-0.0` / non-zero derivatives, and 11-point nodes.
    fn build_depth_4_overworld_style_spline() -> CubicSpline {
        let leaf_ridges = CubicSpline::multipoint(
            3,
            vec![
                cpt(-0.75, 0.4, -0.35),
                cpt(-0.2, 0.0, 0.05),
                cpt(0.15, -0.0, 0.42),
                cpt(0.6, -0.5, 0.95),
            ],
        )
        .unwrap();

        let shared_ridges_folded = CubicSpline::multipoint(
            2,
            vec![
                cpt(-0.9, 0.25, -0.5),
                pt(-0.3, 0.0, leaf_ridges.clone()),
                pt(0.25, 0.75, leaf_ridges),
                cpt(0.8, -0.2, 1.2),
            ],
        )
        .unwrap();

        let erosion_branch = CubicSpline::multipoint(
            1,
            vec![
                pt(-0.85, 0.0, shared_ridges_folded.clone()),
                cpt(-0.4, 0.3, 0.1),
                pt(0.0, -0.25, shared_ridges_folded.clone()),
                cpt(0.45, 0.0, -0.15),
                pt(0.9, 0.6, shared_ridges_folded),
            ],
        )
        .unwrap();

        // 11-point root (same max width as overworld/offset and overworld/factor).
        CubicSpline::multipoint(
            0,
            vec![
                cpt(-1.1, 0.0, -0.8),
                cpt(-0.85, 0.15, -0.45),
                cpt(-0.6, 0.0, -0.15),
                pt(-0.35, 0.4, erosion_branch.clone()),
                cpt(-0.15, 0.0, 0.02),
                pt(0.05, -0.3, erosion_branch.clone()),
                cpt(0.25, 0.5, 0.3),
                pt(0.45, 0.0, erosion_branch),
                cpt(0.65, -0.2, 0.6),
                cpt(0.85, 0.35, 0.9),
                cpt(1.05, -0.45, 1.15),
            ],
        )
        .unwrap()
    }

    #[test]
    fn compiled_arena_matches_recursive_reference_bit_for_bit_across_depth_4_splines() {
        let root = build_depth_4_overworld_style_spline();
        let inputs = vec![
            noise_input(11, 0.09, 0.05),
            noise_input(23, 0.13, 0.07),
            noise_input(37, 0.17, 0.09),
            noise_input(53, 0.21, 0.11),
        ];
        let sampler = SplineSampler::new(&root, &inputs).unwrap();
        assert_eq!(sampler.coordinate_count(), 4);
        // Shared `Arc` subtrees are deduplicated into 4 unique compiled nodes.
        assert_eq!(sampler.compiled.nodes.len(), 4);
        assert!(sampler.compiled.nodes.iter().all(|node| node.linear_scan));

        // Scalar evaluation for <= INLINE_COORDINATES uses the stack array without scratch.
        let mut scalar_context = SamplerContext::default();
        let volume = DensityVolume::new([5, 9, 5], [-12, -32, 7], [3, 5, 3]).unwrap();
        let mut context = SamplerContext::default();
        let mut bulk = vec![0.0; volume.size()];
        sampler
            .sample_volume(&mut context, &mut bulk, volume)
            .unwrap();

        let mut coord_volumes = vec![vec![0.0; volume.size()]; inputs.len()];
        for (input, buf) in inputs.iter().zip(&mut coord_volumes) {
            input.sample_volume(&mut context, buf, volume).unwrap();
        }

        visit(volume, |index, position| {
            let expected = root.sample(&mut |id| Ok(coord_volumes[id][index])).unwrap();
            assert_f32_exact(bulk[index], expected, "depth-4 bulk");

            let scalar = sampler.sample_value(&mut scalar_context, position).unwrap();
            let expected_scalar = root
                .sample(&mut |id| inputs[id].sample_value(&mut context, position))
                .unwrap();
            assert_f32_exact(scalar, expected_scalar, "depth-4 scalar");
            Ok(())
        })
        .unwrap();
        assert!(scalar_context.scratch.is_empty());

        // Constant root spline: oversized buffer tail fill + zero coordinates.
        let constant = SplineSampler::new(&CubicSpline::Constant(-0.0), &inputs).unwrap();
        assert_eq!(constant.coordinate_count(), 0);
        assert_eq!(
            constant
                .sample_value(&mut scalar_context, [1, 2, 3])
                .unwrap()
                .to_bits(),
            (-0.0_f32).to_bits()
        );
        let mut oversized = vec![19.0; volume.size() + 3];
        constant
            .sample_volume(&mut context, &mut oversized, volume)
            .unwrap();
        assert!(
            oversized
                .iter()
                .all(|v| v.to_bits() == (-0.0_f32).to_bits())
        );
        let mut oversized_needed = vec![19.0; volume.size() + 2];
        let mask = vec![0b101_u64; 25];
        constant
            .sample_needed(&mut context, &mut oversized_needed, volume, &mask)
            .unwrap();
        assert!(
            oversized_needed
                .iter()
                .all(|v| v.to_bits() == (-0.0_f32).to_bits())
        );
        // Vanilla 26.4 accepts a NaN constant spline: it compiles to a plain
        // constant sampler returning NaN.
        let nan_constant = SplineSampler::new(&CubicSpline::Constant(f32::NAN), &inputs).unwrap();
        assert_eq!(nan_constant.coordinate_count(), 0);
        assert_eq!(
            nan_constant
                .sample_value(&mut scalar_context, [1, 2, 3])
                .unwrap()
                .to_bits(),
            f32::NAN.to_bits()
        );
    }

    #[test]
    fn compiled_arena_preserves_nan_unsorted_duplicate_and_wide_point_semantics() {
        #[derive(Debug)]
        struct FixedValues(Vec<f32>);
        impl DensitySampler for FixedValues {
            fn sample_value(
                &self,
                _: &mut SamplerContext,
                position: [i32; 3],
            ) -> Result<f32, SampleError> {
                Ok(self.0[position[0] as usize])
            }
            fn sample_volume(
                &self,
                _: &mut SamplerContext,
                output: &mut [f32],
                volume: DensityVolume,
            ) -> Result<(), SampleError> {
                check_buffer(output, volume)?;
                output[..volume.size()].copy_from_slice(&self.0[..volume.size()]);
                Ok(())
            }
        }

        let probe_inputs = vec![
            f32::NEG_INFINITY,
            -10.0,
            -2.0,
            -1.0,
            -0.5,
            -0.0,
            0.0,
            0.25,
            1.0,
            2.5,
            5.0,
            7.5,
            10.0,
            20.0,
            f32::INFINITY,
            f32::NAN,
        ];
        let volume = DensityVolume::new([probe_inputs.len() as i32, 1, 1], [0; 3], [1; 3]).unwrap();
        let coord: Arc<dyn DensitySampler> = Arc::new(FixedValues(probe_inputs.clone()));

        let unsorted = CubicSpline::multipoint(
            0,
            vec![
                cpt(1.0, 0.5, 10.0),
                cpt(-1.0, -0.25, 20.0),
                cpt(0.0, 1.0, 30.0),
            ],
        )
        .unwrap();

        let nan_location = CubicSpline::multipoint(
            0,
            vec![
                cpt(5.0, 0.5, 1.0),
                cpt(f32::NAN, 0.0, 2.0),
                cpt(10.0, -0.5, 3.0),
            ],
        )
        .unwrap();

        let duplicate_zeros = CubicSpline::multipoint(
            0,
            vec![
                cpt(-0.0, 0.0, 1.0),
                cpt(0.0, 2.0, 2.0),
                cpt(0.0, -0.0, 3.0),
                cpt(1.0, 1.0, 4.0),
            ],
        )
        .unwrap();

        let wide_25 = CubicSpline::multipoint(
            0,
            (0..25_usize)
                .map(|i| {
                    cpt(
                        -2.0 + 0.5 * i as f32,
                        if i.is_multiple_of(2) {
                            0.2 * i as f32
                        } else {
                            -0.15 * i as f32
                        },
                        i as f32 * 1.25,
                    )
                })
                .collect(),
        )
        .unwrap();

        // NaN input short-circuits before either endpoint.
        let nan_endpoint =
            CubicSpline::multipoint(0, vec![cpt(-1.0, 0.0, 100.0), cpt(1.0, -0.0, 200.0)]).unwrap();

        // Nested Constant(NaN) is legal in a multipoint spline and propagates only when hit.
        let nested_nan_const =
            CubicSpline::multipoint(0, vec![cpt(0.0, 0.0, 42.0), cpt(2.0, 0.0, f32::NAN)]).unwrap();

        let cases = [
            ("unsorted", unsorted, false),
            ("nan_location", nan_location, false),
            ("duplicate_zeros", duplicate_zeros, true),
            ("wide_25", wide_25, false),
            ("nan_endpoint", nan_endpoint, true),
            ("nested_nan_const", nested_nan_const, true),
        ];

        let mut context = SamplerContext::default();
        for (name, spline, expect_linear) in cases {
            let sampler = SplineSampler::new(&spline, std::slice::from_ref(&coord)).unwrap();
            assert_eq!(
                sampler.compiled.nodes[0].linear_scan, expect_linear,
                "{name}"
            );

            let mut bulk = vec![0.0; volume.size()];
            sampler
                .sample_volume(&mut context, &mut bulk, volume)
                .unwrap();

            for (i, &input) in probe_inputs.iter().enumerate() {
                let expected = spline.sample(&mut |_| Ok(input)).unwrap();
                let scalar = sampler
                    .sample_value(&mut context, [i as i32, 0, 0])
                    .unwrap();
                assert_f32_exact(bulk[i], expected, &format!("{name} bulk[{i}] ({input})"));
                assert_f32_exact(scalar, expected, &format!("{name} scalar[{i}] ({input})"));
            }
        }
    }

    #[test]
    fn compiled_arena_overflow_coordinates_above_inline_limit_matches_reference() {
        const COORDS: usize = INLINE_COORDINATES + 4;
        let inputs: Vec<Arc<dyn DensitySampler>> = (0..COORDS)
            .map(|i| noise_input(100 + i as i64, 0.11 + 0.01 * i as f64, 0.07))
            .collect();

        // 12-coordinate spline tree exercising overflow scratch paths (> INLINE_COORDINATES).
        let mut spline =
            CubicSpline::multipoint(COORDS - 1, vec![cpt(-0.5, 0.2, -1.5), cpt(0.5, -0.3, 2.25)])
                .unwrap();
        for coord in (0..COORDS - 1).rev() {
            let first = if coord.is_multiple_of(2) {
                cpt(-0.6, 0.0, coord as f32 * 0.25)
            } else {
                pt(-0.6, 0.0, spline.clone())
            };
            spline = CubicSpline::multipoint(
                coord,
                vec![first, pt(0.0, 0.4, spline.clone()), pt(0.6, -0.2, spline)],
            )
            .unwrap();
        }

        let sampler = SplineSampler::new(&spline, &inputs).unwrap();
        assert_eq!(sampler.coordinate_count(), COORDS);
        assert_eq!(sampler.compiled.nodes.len(), COORDS);

        let volume = DensityVolume::new([3, 5, 3], [-4, -8, 2], [2, 3, 2]).unwrap();
        let mut context = SamplerContext::default();
        let mut bulk = vec![0.0; volume.size()];
        sampler
            .sample_volume(&mut context, &mut bulk, volume)
            .unwrap();

        let mask = [
            0b10101_u64,
            0b01010,
            0,
            0b11111,
            0b00100,
            0b10001,
            0,
            0b01110,
            0b11011,
        ];
        let mut masked = vec![19.0; volume.size()];
        sampler
            .sample_needed(&mut context, &mut masked, volume, &mask)
            .unwrap();

        let mut coord_volumes = vec![vec![0.0; volume.size()]; COORDS];
        for (input, buf) in inputs.iter().zip(&mut coord_volumes) {
            input.sample_volume(&mut context, buf, volume).unwrap();
        }

        let mut scalar_context = SamplerContext::default();
        visit(volume, |index, position| {
            let expected_bulk = spline
                .sample(&mut |id| Ok(coord_volumes[id][index]))
                .unwrap();
            assert_f32_exact(bulk[index], expected_bulk, "overflow bulk");
            let scalar = sampler.sample_value(&mut scalar_context, position).unwrap();
            let expected_scalar = spline
                .sample(&mut |id| inputs[id].sample_value(&mut context, position))
                .unwrap();
            assert_f32_exact(scalar, expected_scalar, "overflow scalar");
            let col = index / 5;
            let y = index % 5;
            if (mask[col] >> y) & 1 == 1 {
                assert_f32_exact(masked[index], expected_bulk, "overflow sample_needed");
            } else {
                assert_eq!(masked[index].to_bits(), 19.0_f32.to_bits());
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(scalar_context.scratch.len(), 1);

        // Overflow `sample_value` path short-circuits on NaN coordinates (id >= INLINE_COORDINATES).
        #[derive(Debug)]
        struct NanCounter(AtomicUsize);
        impl DensitySampler for NanCounter {
            fn sample_value(
                &self,
                _: &mut SamplerContext,
                _: [i32; 3],
            ) -> Result<f32, SampleError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(f32::NAN)
            }
        }
        let nan_coord = Arc::new(NanCounter(AtomicUsize::new(0)));
        let inner = CubicSpline::multipoint(COORDS - 1, vec![cpt(0.0, -0.0, 9.0)]).unwrap();
        let mut chain = CubicSpline::multipoint(
            COORDS - 1,
            vec![pt(-1.0, 0.0, inner.clone()), pt(1.0, 0.0, inner)],
        )
        .unwrap();
        for coord in (0..COORDS - 1).rev() {
            chain = CubicSpline::multipoint(coord, vec![pt(0.0, 0.0, chain)]).unwrap();
        }
        let mut nan_inputs: Vec<Arc<dyn DensitySampler>> = (0..COORDS - 1)
            .map(|_| Arc::new(ConstantSampler(0.0)) as Arc<dyn DensitySampler>)
            .collect();
        nan_inputs.push(Arc::clone(&nan_coord) as Arc<dyn DensitySampler>);
        let nan_sampler = SplineSampler::new(&chain, &nan_inputs).unwrap();
        assert!(
            nan_sampler
                .sample_value(&mut context, [0; 3])
                .unwrap()
                .is_nan()
        );
        assert_eq!(nan_coord.0.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn lazy_coordinate_evaluation_skips_unreachable_branches_and_reuses_warm_scratch() {
        #[derive(Debug)]
        struct LoggedCoord {
            id: usize,
            inner: Arc<dyn DensitySampler>,
            log: Arc<Mutex<Vec<usize>>>,
            scalar_calls: AtomicUsize,
            bulk_calls: AtomicUsize,
        }
        impl DensitySampler for LoggedCoord {
            fn sample_value(
                &self,
                context: &mut SamplerContext,
                position: [i32; 3],
            ) -> Result<f32, SampleError> {
                self.scalar_calls.fetch_add(1, Ordering::Relaxed);
                self.log.lock().unwrap().push(self.id);
                self.inner.sample_value(context, position)
            }
            fn sample_volume(
                &self,
                context: &mut SamplerContext,
                buffer: &mut [f32],
                volume: DensityVolume,
            ) -> Result<(), SampleError> {
                self.bulk_calls.fetch_add(1, Ordering::Relaxed);
                self.log.lock().unwrap().push(self.id);
                self.inner.sample_volume(context, buffer, volume)
            }
        }

        // Root reads coord 0. Below -0.5 -> Constant(3.0). Between 0.5 and 1.5 ->
        // interpolates left = coord 2, right = coord 1. Above 1.5 -> coord 3.
        let make_leaf = |coord: usize, val: f32| {
            CubicSpline::multipoint(coord, vec![cpt(0.0, 1.0, val)]).unwrap()
        };
        let root = CubicSpline::multipoint(
            0,
            vec![
                cpt(-0.5, 0.0, 3.0),
                pt(0.5, 0.0, make_leaf(2, 10.0)),
                pt(1.5, 0.0, make_leaf(1, 20.0)),
                pt(2.5, 0.0, make_leaf(3, 30.0)),
            ],
        )
        .unwrap();

        let log = Arc::new(Mutex::new(Vec::new()));
        let wrap = |id: usize, inner: Arc<dyn DensitySampler>| {
            Arc::new(LoggedCoord {
                id,
                inner,
                log: Arc::clone(&log),
                scalar_calls: AtomicUsize::new(0),
                bulk_calls: AtomicUsize::new(0),
            })
        };

        // Case 1: Ocean-like tile (coord 0 == -1.0 everywhere) -> coords 1, 2, 3 never evaluated.
        let ocean_coords = [
            wrap(0, Arc::new(ConstantSampler(-1.0))),
            wrap(1, Arc::new(ConstantSampler(0.0))),
            wrap(2, Arc::new(ConstantSampler(0.0))),
            wrap(3, Arc::new(ConstantSampler(0.0))),
        ];
        let ocean_inputs: Vec<Arc<dyn DensitySampler>> = ocean_coords
            .iter()
            .map(|c| Arc::clone(c) as Arc<dyn DensitySampler>)
            .collect();
        let ocean_sampler = SplineSampler::new(&root, &ocean_inputs).unwrap();
        let mut context = SamplerContext::default();
        let volume = DensityVolume::new([4, 2, 4], [0; 3], [1; 3]).unwrap();
        let mut output = vec![0.0; volume.size()];
        ocean_sampler
            .sample_volume(&mut context, &mut output, volume)
            .unwrap();
        assert!(output.iter().all(|&v| v == 3.0));
        assert_eq!(ocean_coords[0].bulk_calls.load(Ordering::Relaxed), 1);
        assert_eq!(ocean_coords[1].bulk_calls.load(Ordering::Relaxed), 0);
        assert_eq!(ocean_coords[2].bulk_calls.load(Ordering::Relaxed), 0);
        assert_eq!(ocean_coords[3].bulk_calls.load(Ordering::Relaxed), 0);
        assert_eq!(ocean_sampler.sample_value(&mut context, [0; 3]), Ok(3.0));
        assert_eq!(ocean_coords[1].scalar_calls.load(Ordering::Relaxed), 0);
        assert_eq!(ocean_coords[2].scalar_calls.load(Ordering::Relaxed), 0);
        assert_eq!(ocean_coords[3].scalar_calls.load(Ordering::Relaxed), 0);

        // Case 2: Interior interval (coord 0 == 1.0 -> left=coord 2, right=coord 1) verifies
        // exact lazy evaluation order [0, 2, 1] and leaves coord 3 untouched.
        log.lock().unwrap().clear();
        let mid_coords = [
            wrap(0, Arc::new(ConstantSampler(1.0))),
            wrap(1, Arc::new(ConstantSampler(0.25))),
            wrap(2, Arc::new(ConstantSampler(-0.5))),
            wrap(3, Arc::new(ConstantSampler(0.0))),
        ];
        let mid_inputs: Vec<Arc<dyn DensitySampler>> = mid_coords
            .iter()
            .map(|c| Arc::clone(c) as Arc<dyn DensitySampler>)
            .collect();
        let mid_sampler = SplineSampler::new(&root, &mid_inputs).unwrap();
        mid_sampler
            .sample_volume(&mut context, &mut output, volume)
            .unwrap();
        assert_eq!(*log.lock().unwrap(), vec![0, 2, 1]);
        assert_eq!(mid_coords[3].bulk_calls.load(Ordering::Relaxed), 0);

        // Warm scratch reuse: repeated bulk calls reuse the same retained Vec allocations.
        let all_coords = [
            wrap(
                0,
                Arc::new(GradientSampler::new(
                    Axis::X,
                    TilingMode::ClampToEdge,
                    0,
                    3,
                    -1.0,
                    3.0,
                )),
            ),
            wrap(1, Arc::new(ConstantSampler(0.25))),
            wrap(2, Arc::new(ConstantSampler(-0.5))),
            wrap(3, Arc::new(ConstantSampler(0.75))),
        ];
        let all_inputs: Vec<Arc<dyn DensitySampler>> = all_coords
            .iter()
            .map(|c| Arc::clone(c) as Arc<dyn DensitySampler>)
            .collect();
        let all_sampler = SplineSampler::new(&root, &all_inputs).unwrap();
        all_sampler
            .sample_volume(&mut context, &mut output, volume)
            .unwrap();
        let retained_allocs: Vec<(usize, usize)> = context
            .scratch
            .iter()
            .map(|buf| (buf.as_ptr() as usize, buf.capacity()))
            .collect();
        assert_eq!(retained_allocs.len(), 4);
        all_sampler
            .sample_volume(&mut context, &mut output, volume)
            .unwrap();
        let after_allocs: Vec<(usize, usize)> = context
            .scratch
            .iter()
            .map(|buf| (buf.as_ptr() as usize, buf.capacity()))
            .collect();
        assert_eq!(after_allocs.len(), retained_allocs.len());
        for entry in &after_allocs {
            assert!(
                retained_allocs.contains(entry),
                "warm scratch buffer was reallocated: {entry:?}"
            );
        }
    }

    #[test]
    fn sample_needed_evaluates_only_masked_cells_and_forwards_mask_to_coordinates() {
        #[derive(Debug)]
        struct Spoiled {
            inner: NoiseSampler,
            spoiled: AtomicUsize,
            needed_calls: AtomicUsize,
            volume_calls: AtomicUsize,
        }
        impl DensitySampler for Spoiled {
            fn sample_value(
                &self,
                context: &mut SamplerContext,
                position: [i32; 3],
            ) -> Result<f32, SampleError> {
                self.inner.sample_value(context, position)
            }
            fn sample_volume(
                &self,
                context: &mut SamplerContext,
                buffer: &mut [f32],
                volume: DensityVolume,
            ) -> Result<(), SampleError> {
                self.volume_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.sample_volume(context, buffer, volume)
            }
            fn sample_needed(
                &self,
                context: &mut SamplerContext,
                buffer: &mut [f32],
                volume: DensityVolume,
                needed: &[u64],
            ) -> Result<(), SampleError> {
                self.needed_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.sample_volume(context, buffer, volume)?;
                let size_y = volume.sizes()[1];
                for (index, value) in buffer[..volume.size()].iter_mut().enumerate() {
                    if (needed[index / size_y] >> (index % size_y)) & 1 == 0 {
                        *value = f32::NAN;
                        self.spoiled.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Ok(())
            }
        }

        let root = build_depth_4_overworld_style_spline();
        let spoiled_coords: [Arc<Spoiled>; 4] = std::array::from_fn(|i| {
            Arc::new(Spoiled {
                inner: NoiseSampler {
                    noise: Arc::new(PerlinNoise::new(&mut LegacyRandom::new(200 + i as i64))),
                    xz_scale: 0.08 + 0.02 * i as f64,
                    y_scale: 0.11,
                },
                spoiled: AtomicUsize::new(0),
                needed_calls: AtomicUsize::new(0),
                volume_calls: AtomicUsize::new(0),
            })
        });
        let inputs: Vec<Arc<dyn DensitySampler>> = spoiled_coords
            .iter()
            .map(|s| Arc::clone(s) as Arc<dyn DensitySampler>)
            .collect();
        let sampler = SplineSampler::new(&root, &inputs).unwrap();
        let mut context = SamplerContext::default();

        // Test regular masked volume, exact `size_y == 64` boundary, high-bit mask clamping,
        // and extra trailing mask entries.
        for (sizes, minimum, steps, extra_mask) in [
            ([4, 49, 4], [-8, -64, 4], [4, 8, 4], 0_usize),
            ([3, 64, 2], [32, -64, -16], [4, 6, 4], 3_usize),
            ([2, 5, 2], [0, 0, 0], [1, 1, 1], 2_usize),
        ] {
            let volume = DensityVolume::new(sizes, minimum, steps).unwrap();
            let [sx, sy, sz] = volume.sizes();
            let columns = sx * sz;
            let mut full = vec![0.0; volume.size()];
            sampler
                .sample_volume(&mut context, &mut full, volume)
                .unwrap();

            let mut mask: Vec<u64> = (0..columns + extra_mask)
                .map(|col| match col % 4 {
                    0 => 0,
                    1 => 1_u64 | (1_u64 << (sy - 1)),
                    2 => 0x5555_5555_5555_5555_u64,
                    _ => u64::MAX,
                })
                .collect();
            mask[0] = 0;

            for coord in &spoiled_coords {
                coord.spoiled.store(0, Ordering::Relaxed);
                coord.needed_calls.store(0, Ordering::Relaxed);
                coord.volume_calls.store(0, Ordering::Relaxed);
            }

            let mut masked = vec![19.0; volume.size()];
            sampler
                .sample_needed(&mut context, &mut masked, volume, &mask)
                .unwrap();

            let valid_y_mask = u64::MAX >> (64 - sy);
            for (col, &col_mask) in mask[..columns].iter().enumerate() {
                let wanted = col_mask & valid_y_mask;
                for y in 0..sy {
                    let index = col * sy + y;
                    if (wanted >> y) & 1 == 1 {
                        assert_f32_exact(
                            masked[index],
                            full[index],
                            &format!("sample_needed {sizes:?} col={col} y={y}"),
                        );
                    } else {
                        assert_eq!(
                            masked[index].to_bits(),
                            19.0_f32.to_bits(),
                            "unneeded cell overwritten at {sizes:?} col={col} y={y}"
                        );
                    }
                }
            }
            assert_eq!(spoiled_coords[0].needed_calls.load(Ordering::Relaxed), 1);
            assert_eq!(spoiled_coords[0].volume_calls.load(Ordering::Relaxed), 0);
            assert!(spoiled_coords[0].spoiled.load(Ordering::Relaxed) > 0);
        }

        // All-zero mask: evaluates zero coordinates and writes zero output cells.
        let volume = DensityVolume::new([3, 8, 3], [0; 3], [1; 3]).unwrap();
        for coord in &spoiled_coords {
            coord.needed_calls.store(0, Ordering::Relaxed);
            coord.volume_calls.store(0, Ordering::Relaxed);
        }
        let mut untouched = vec![19.0; volume.size()];
        sampler
            .sample_needed(&mut context, &mut untouched, volume, &[0; 9])
            .unwrap();
        assert!(untouched.iter().all(|v| v.to_bits() == 19.0_f32.to_bits()));
        for coord in &spoiled_coords {
            assert_eq!(coord.needed_calls.load(Ordering::Relaxed), 0);
            assert_eq!(coord.volume_calls.load(Ordering::Relaxed), 0);
        }

        // Unusable masks (`size_y == 65` or short mask slice) fall back to full `sample_volume`.
        let tall = DensityVolume::new([2, 65, 2], [0; 3], [1; 3]).unwrap();
        let mut tall_full = vec![0.0; tall.size()];
        let mut tall_needed = vec![19.0; tall.size()];
        sampler
            .sample_volume(&mut context, &mut tall_full, tall)
            .unwrap();
        for coord in &spoiled_coords {
            coord.needed_calls.store(0, Ordering::Relaxed);
            coord.volume_calls.store(0, Ordering::Relaxed);
        }
        sampler
            .sample_needed(&mut context, &mut tall_needed, tall, &[1; 4])
            .unwrap();
        assert_eq!(
            tall_needed
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            tall_full
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
        assert_eq!(spoiled_coords[0].needed_calls.load(Ordering::Relaxed), 0);
        assert_eq!(spoiled_coords[0].volume_calls.load(Ordering::Relaxed), 1);

        let short_mask_vol = DensityVolume::new([2, 4, 2], [0; 3], [1; 3]).unwrap();
        let mut short_full = vec![0.0; short_mask_vol.size()];
        let mut short_needed = vec![19.0; short_mask_vol.size()];
        sampler
            .sample_volume(&mut context, &mut short_full, short_mask_vol)
            .unwrap();
        sampler
            .sample_needed(&mut context, &mut short_needed, short_mask_vol, &[0; 3])
            .unwrap();
        assert_eq!(
            short_needed
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            short_full
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn sample_needed_skips_lazy_coordinates_only_referenced_in_unneeded_cells_and_handles_errors() {
        let fail_branch = CubicSpline::multipoint(1, vec![cpt(0.0, 0.0, 11.0)]).unwrap();
        let root = CubicSpline::multipoint(0, vec![cpt(-1.0, 0.0, 7.0), pt(1.0, 0.0, fail_branch)])
            .unwrap();
        let inputs: Vec<Arc<dyn DensitySampler>> = vec![
            Arc::new(GradientSampler::new(
                Axis::X,
                TilingMode::ClampToEdge,
                0,
                1,
                -2.0,
                0.0,
            )),
            Arc::new(GradientSampler::new(
                Axis::X,
                TilingMode::Repeat,
                0,
                0,
                0.0,
                1.0,
            )),
        ];
        let sampler = SplineSampler::new(&root, &inputs).unwrap();
        let volume = DensityVolume::new([2, 2, 1], [0; 3], [1; 3]).unwrap();

        // Only column 0 (x = 0, coord0 == -2.0 -> Constant(7.0)) is needed: failing coord 1 is skipped.
        let mut context = SamplerContext::default();
        let mut output = [19.0; 4];
        sampler
            .sample_needed(&mut context, &mut output, volume, &[0b01, 0])
            .unwrap();
        assert_eq!(output, [7.0, 19.0, 19.0, 19.0]);
        assert_eq!(context.scratch.len(), 1);

        // When column 1 IS needed, completed column 0 cell is preserved and both scratch buffers return.
        context.clear_scratch();
        let mut output_err = [19.0; 4];
        assert_eq!(
            sampler.sample_needed(&mut context, &mut output_err, volume, &[0b10, 0b01]),
            Err(SampleError::ZeroGradientPeriod)
        );
        assert_eq!(output_err, [19.0, 7.0, 19.0, 19.0]);
        assert_eq!(context.scratch.len(), 2);

        // Buffer length errors reject before any child evaluation.
        let mut too_short = [19.0; 3];
        assert_eq!(
            sampler.sample_needed(&mut context, &mut too_short, volume, &[0b11, 0b11]),
            Err(SampleError::Volume(DensityError::BufferTooShort))
        );
        let mut too_long = [19.0; 5];
        assert_eq!(
            sampler.sample_needed(&mut context, &mut too_long, volume, &[0b11, 0b11]),
            Err(SampleError::ExactBufferSizeRequired)
        );
    }

    #[test]
    fn spline_sampler_preserves_range_and_public_api_contracts() {
        let spline = build_depth_4_overworld_style_spline();
        let bounds = spline
            .range(&mut |_| Interval::new(-1.5, 1.5).unwrap())
            .unwrap();
        assert!(bounds.min().is_finite() && bounds.max().is_finite());
        assert!(bounds.min() <= bounds.max());

        let inputs: Vec<Arc<dyn DensitySampler>> = (0..4)
            .map(|i| Arc::new(ConstantSampler(i as f32 * 0.25)) as Arc<dyn DensitySampler>)
            .collect();
        let sampler = SplineSampler::new(&spline, &inputs).unwrap();
        let cloned = sampler.clone();
        assert_eq!(cloned.coordinate_count(), 4);
        assert!(!format!("{cloned:?}").is_empty());
        let pointwise = cloned.pointwise_inputs().unwrap();
        assert_eq!(pointwise.len(), 4);
        for (actual, expected) in pointwise.into_iter().zip(&inputs) {
            assert!(Arc::ptr_eq(actual, expected));
        }
    }

    #[test]
    fn simd_depth_4_splines_match_reference_bit_for_bit_across_all_isas_and_volumes() {
        let root = build_depth_4_overworld_style_spline();
        let inputs = vec![
            noise_input(11, 0.09, 0.05),
            noise_input(23, 0.13, 0.07),
            noise_input(37, 0.17, 0.09),
            noise_input(53, 0.21, 0.11),
        ];
        let sampler = SplineSampler::new(&root, &inputs).unwrap();
        let CompiledChild::Node(compiled_root) = sampler.compiled.root else {
            panic!("expected multipoint root");
        };
        let mut context = SamplerContext::default();

        // Exercise `[5,1,5]` (25), `[16,1,16]` (256), `[1,1,1]` (1), `[17,1,1]` (17), and 3D `[5,49,5]`.
        for (label, sizes, steps) in [
            ("5x1x5", [5, 1, 5], [4, 1, 4]),
            ("16x1x16", [16, 1, 16], [1, 1, 1]),
            ("1x1x1", [1, 1, 1], [1, 1, 1]),
            ("17x1x1", [17, 1, 1], [2, 1, 1]),
            ("5x49x5", [5, 49, 5], [4, 8, 4]),
        ] {
            let volume = DensityVolume::new(sizes, [-12, -32, 7], steps).unwrap();
            let mut coord_volumes = vec![vec![0.0_f32; volume.size()]; inputs.len()];
            for (input, buf) in inputs.iter().zip(&mut coord_volumes) {
                input.sample_volume(&mut context, buf, volume).unwrap();
            }
            let expected: Vec<f32> = (0..volume.size())
                .map(|i| root.sample(&mut |id| Ok(coord_volumes[id][i])).unwrap())
                .collect();
            let slices: Vec<&[f32]> = coord_volumes.iter().map(Vec::as_slice).collect();

            // Full volume starting at 0, plus non-zero `start_index` mimicking post-lazy tail.
            for start_index in [0_usize, 1.min(volume.size())] {
                let expected_tail = &expected[start_index..];
                horizon_simd::testing::assert_all_isas_bit_exact(
                    &format!("depth4_{label}_start{start_index}"),
                    Some(expected_tail),
                    |isa| {
                        let mut out = vec![0.0_f32; expected_tail.len()];
                        eval_volume_infallible_isa(
                            isa,
                            &sampler.compiled,
                            compiled_root,
                            &slices,
                            &mut out,
                            start_index,
                        );
                        out
                    },
                );
            }

            // Also verify `eval_needed_infallible_isa` on 3D volumes (band + sparse + alternating).
            if sizes[1] > 1 && sizes[1] <= 64 {
                let sy = sizes[1] as usize;
                let cols = (sizes[0] * sizes[2]) as usize;
                let valid_y_mask = u64::MAX >> (64 - sy);
                let mask: Vec<u64> = (0..cols)
                    .map(|col| match col % 4 {
                        0 => 0,
                        1 => 0x0000_000F_FFFF_FC00_u64, // 30-cell contiguous band
                        2 => 0x5555_5555_5555_5555_u64, // alternating sparse
                        _ => u64::MAX,                  // full column
                    })
                    .collect();
                let mut expected_masked = vec![19.0_f32; volume.size()];
                for (col, &col_mask) in mask.iter().enumerate() {
                    let wanted = col_mask & valid_y_mask;
                    for y in 0..sy {
                        if (wanted >> y) & 1 == 1 {
                            let idx = col * sy + y;
                            expected_masked[idx] = expected[idx];
                        }
                    }
                }
                let mut spoiled_coords = coord_volumes.clone();
                for buf in &mut spoiled_coords {
                    for (col, &col_mask) in mask.iter().enumerate() {
                        let wanted = col_mask & valid_y_mask;
                        for y in 0..sy {
                            if (wanted >> y) & 1 == 0 {
                                buf[col * sy + y] = f32::NAN;
                            }
                        }
                    }
                }
                let spoiled_slices: Vec<&[f32]> =
                    spoiled_coords.iter().map(Vec::as_slice).collect();
                let tail = NeededTail {
                    mask: &mask,
                    size_y: sy,
                    valid_y_mask,
                    start_col: 0,
                    first_col_bits: mask[0] & valid_y_mask,
                };
                horizon_simd::testing::assert_all_isas_bit_exact(
                    &format!("depth4_needed_{label}"),
                    Some(&expected_masked),
                    |isa| {
                        let mut out = vec![19.0_f32; volume.size()];
                        eval_needed_infallible_isa(
                            isa,
                            &sampler.compiled,
                            compiled_root,
                            &spoiled_slices,
                            &mut out,
                            tail,
                        );
                        out
                    },
                );
            }
        }
    }

    #[test]
    fn simd_edge_cases_match_reference_bit_for_bit_across_all_isas() {
        let dummy: Vec<Arc<dyn DensitySampler>> = vec![Arc::new(ConstantSampler(0.0))];

        // Mix of coherent runs, divergent runs, boundary knots, ±0.0, ±∞, NaN, and odd length (37).
        let probe: Vec<f32> = vec![
            // Chunk with lane 0 interior and lane 1 at exact loc[0] (duplicate/first==1 trap).
            0.5,
            0.0,
            -0.0,
            0.25,
            1.0,
            -1.0,
            2.0,
            3.0,
            // Infinites & zero derivatives.
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            // NaNs mixed with valid lanes (lane 0 NaN and non-lane-0 NaN).
            f32::NAN,
            0.125,
            -0.5,
            0.75,
            -f32::NAN,
            1.5,
            -2.0,
            5.0,
            // Coherent interior run of 8 lanes.
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            // Odd tail of 5 lanes (total 37 = 2*16 + 5 = 4*8 + 5 = 9*4 + 1).
            6.0,
            3.0,
            0.0,
            -0.0,
            f32::NAN,
        ];

        let duplicate_zeros = CubicSpline::multipoint(
            0,
            vec![
                cpt(-0.0, 0.0, 1.0),
                cpt(0.0, 2.0, 2.0),
                cpt(0.0, -0.0, 3.0),
                cpt(1.0, 1.0, 4.0),
            ],
        )
        .unwrap();

        let equal_endpoints =
            CubicSpline::multipoint(0, vec![cpt(-0.0, 0.0, -0.0), cpt(0.0, -0.0, 5.0)]).unwrap();

        let first_interval_nan_right =
            CubicSpline::multipoint(0, vec![cpt(0.0, 0.0, 42.0), cpt(2.0, -0.0, f32::NAN)])
                .unwrap();

        let zero_deriv_inf = CubicSpline::multipoint(
            0,
            vec![
                cpt(-1.0, 0.0, -100.0),
                cpt(0.0, 1.5, 0.0),
                cpt(1.0, -0.0, 200.0),
            ],
        )
        .unwrap();

        let nonzero_deriv_inf = CubicSpline::multipoint(
            0,
            vec![
                cpt(-1.0, 0.5, -10.0),
                cpt(0.0, 0.0, 0.0),
                cpt(1.0, -0.5, 10.0),
            ],
        )
        .unwrap();

        let singleton_zero = CubicSpline::multipoint(0, vec![cpt(0.0, 0.0, 7.25)]).unwrap();
        let singleton_slope = CubicSpline::multipoint(0, vec![cpt(0.25, -1.5, 3.5)]).unwrap();

        let unsorted = CubicSpline::multipoint(
            0,
            vec![
                cpt(5.0, 0.5, 10.0),
                cpt(2.0, -0.25, 20.0),
                cpt(10.0, 1.0, 30.0),
            ],
        )
        .unwrap();

        let nan_knot = CubicSpline::multipoint(
            0,
            vec![
                cpt(5.0, 0.5, 1.0),
                cpt(f32::NAN, 0.0, 2.0),
                cpt(10.0, -0.5, 3.0),
            ],
        )
        .unwrap();

        // Exact 16-knot constant leaf (max `Lut16F32` width).
        let leaf_16 = CubicSpline::multipoint(
            0,
            (0..16_usize)
                .map(|i| {
                    cpt(
                        -2.0 + 0.35 * i as f32,
                        if i == 0 || i == 15 {
                            0.0
                        } else if i.is_multiple_of(2) {
                            0.3 * i as f32
                        } else {
                            -0.25 * i as f32
                        },
                        (i as f32 - 7.5) * 0.875,
                    )
                })
                .collect(),
        )
        .unwrap();

        // Wide sorted > 16 knots (`sorted == true`, `linear_scan == false`).
        let wide_25 = CubicSpline::multipoint(
            0,
            (0..25_usize)
                .map(|i| {
                    cpt(
                        -2.0 + 0.5 * i as f32,
                        if i.is_multiple_of(2) {
                            0.2 * i as f32
                        } else {
                            -0.15 * i as f32
                        },
                        i as f32 * 1.25,
                    )
                })
                .collect(),
        )
        .unwrap();

        let cases = [
            ("duplicate_zeros", duplicate_zeros),
            ("equal_endpoints", equal_endpoints),
            ("first_interval_nan_right", first_interval_nan_right),
            ("zero_deriv_inf", zero_deriv_inf),
            ("nonzero_deriv_inf", nonzero_deriv_inf),
            ("singleton_zero", singleton_zero),
            ("singleton_slope", singleton_slope),
            ("unsorted", unsorted),
            ("nan_knot", nan_knot),
            ("leaf_16", leaf_16),
            ("wide_25", wide_25),
        ];

        for (name, spline) in cases {
            let sampler = SplineSampler::new(&spline, &dummy).unwrap();
            let CompiledChild::Node(compiled_root) = sampler.compiled.root else {
                panic!("expected multipoint root");
            };
            let expected: Vec<f32> = probe
                .iter()
                .map(|&x| spline.sample(&mut |_| Ok(x)).unwrap())
                .collect();
            let slices: [&[f32]; 1] = [&probe];
            horizon_simd::testing::assert_all_isas_bit_exact(
                &format!("edge_{name}"),
                Some(&expected),
                |isa| {
                    let mut out = vec![0.0_f32; probe.len()];
                    eval_volume_infallible_isa(
                        isa,
                        &sampler.compiled,
                        compiled_root,
                        &slices,
                        &mut out,
                        0,
                    );
                    out
                },
            );
        }

        // Deeply nested spline (`depth == 7 > SIMD_STACK_DEPTH`) exercising cold deep-stack path.
        let deep_inputs: Vec<Arc<dyn DensitySampler>> = (0..7)
            .map(|i| noise_input(300 + i as i64, 0.05, 0.05))
            .collect();
        let mut deep =
            CubicSpline::multipoint(6, vec![cpt(-0.5, 0.25, -1.0), cpt(0.5, -0.25, 1.5)]).unwrap();
        for c in (0..6).rev() {
            deep = CubicSpline::multipoint(
                c,
                vec![
                    cpt(-1.0, 0.1, c as f32),
                    pt(-0.25, 0.3, deep.clone()),
                    pt(0.75, -0.2, deep),
                ],
            )
            .unwrap();
        }
        let deep_sampler = SplineSampler::new(&deep, &deep_inputs).unwrap();
        let CompiledChild::Node(deep_root) = deep_sampler.compiled.root else {
            panic!("expected multipoint root");
        };
        let deep_vol = DensityVolume::new([17, 1, 1], [0; 3], [1; 3]).unwrap();
        let mut ctx = SamplerContext::default();
        let mut deep_bufs = vec![vec![0.0_f32; deep_vol.size()]; 7];
        for (inp, buf) in deep_inputs.iter().zip(&mut deep_bufs) {
            inp.sample_volume(&mut ctx, buf, deep_vol).unwrap();
        }
        let deep_expected: Vec<f32> = (0..deep_vol.size())
            .map(|i| deep.sample(&mut |id| Ok(deep_bufs[id][i])).unwrap())
            .collect();
        let deep_slices: Vec<&[f32]> = deep_bufs.iter().map(Vec::as_slice).collect();
        horizon_simd::testing::assert_all_isas_bit_exact(
            "deep_7_levels",
            Some(&deep_expected),
            |isa| {
                let mut out = vec![0.0_f32; deep_vol.size()];
                eval_volume_infallible_isa(
                    isa,
                    &deep_sampler.compiled,
                    deep_root,
                    &deep_slices,
                    &mut out,
                    0,
                );
                out
            },
        );

        // Verify both Wisdom caches initialize cleanly to supported ISAs.
        assert!(SPLINE_WISDOM_SMALL.isa().is_supported());
        assert!(SPLINE_WISDOM_LARGE.isa().is_supported());
    }

    #[test]
    fn simd_nested_edge_cases_exercise_frames_and_nested_lut16_across_all_isas() {
        let dummy: Vec<Arc<dyn DensitySampler>> = vec![
            Arc::new(ConstantSampler(0.0)),
            Arc::new(ConstantSampler(0.0)),
        ];

        // Child probe exercising NaN, -NaN, ±0.0, ±∞, exact knot hits, and coherent + divergent chunks.
        let child_probe: Vec<f32> = vec![
            0.5,
            0.0,
            -0.0,
            0.25,
            1.0,
            -1.0,
            2.0,
            3.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            -f32::NAN,
            0.125,
            -0.5,
            0.75,
            1.5,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            6.0,
            3.0,
            0.0,
            -0.0,
            f32::NAN,
            -2.0,
            4.5,
            0.05,
            -0.05,
            1.25,
            2.5,
            -1.5,
            0.99,
        ];
        let n = child_probe.len();

        let nested_leaf_2 =
            CubicSpline::multipoint(1, vec![cpt(0.0, 0.0, 42.0), cpt(2.0, -0.0, f32::NAN)])
                .unwrap();
        let nested_dup_zeros = CubicSpline::multipoint(
            1,
            vec![
                cpt(-0.0, 0.0, 1.0),
                cpt(0.0, 2.0, 2.0),
                cpt(0.0, -0.0, 3.0),
                cpt(1.0, 1.0, 4.0),
            ],
        )
        .unwrap();
        let nested_lut16 = CubicSpline::multipoint(
            1,
            (0..11_usize)
                .map(|i| {
                    cpt(
                        -1.5 + 0.3 * i as f32,
                        if i == 0 || i == 10 {
                            0.0
                        } else {
                            0.2 * (i as f32 - 5.0)
                        },
                        (i as f32 - 4.0) * 0.625,
                    )
                })
                .collect(),
        )
        .unwrap();
        let nested_unsorted = CubicSpline::multipoint(
            1,
            vec![
                cpt(5.0, 0.5, 10.0),
                cpt(2.0, -0.25, 20.0),
                cpt(10.0, 1.0, 30.0),
            ],
        )
        .unwrap();
        let nested_nan_knot = CubicSpline::multipoint(
            1,
            vec![
                cpt(5.0, 0.5, 1.0),
                cpt(f32::NAN, 0.0, 2.0),
                cpt(10.0, -0.5, 3.0),
            ],
        )
        .unwrap();

        // Root on coord 0 with:
        // - nonzero-deriv left endpoint -> nested_dup_zeros (Endpoint frame)
        // - interval [0, 1] -> (nested_dup_zeros, nested_leaf_2) (WaitLeft -> WaitRight)
        // - interval [1, 2] -> (nested_leaf_2, Constant) (WaitLeft -> Constant)
        // - interval [2, 3] -> (Constant, nested_lut16) (WaitRight)
        // - interval [3, 4] -> (nested_lut16, nested_unsorted) (WaitLeft -> WaitRight)
        // - interval [4, 5] -> (nested_unsorted, nested_nan_knot) (WaitLeft -> WaitRight)
        // - nonzero-deriv right endpoint -> nested_lut16 (Endpoint frame)
        let wrapper = CubicSpline::multipoint(
            0,
            vec![
                pt(-1.0, 0.5, nested_dup_zeros),
                pt(0.0, -0.25, nested_leaf_2),
                cpt(1.0, 0.0, 3.25),
                pt(2.0, 0.75, nested_lut16.clone()),
                pt(3.0, -0.4, nested_unsorted),
                pt(4.0, 0.35, nested_nan_knot),
                pt(5.0, -0.6, nested_lut16),
            ],
        )
        .unwrap();

        let sampler = SplineSampler::new(&wrapper, &dummy).unwrap();
        let CompiledChild::Node(compiled_root) = sampler.compiled.root else {
            panic!("expected multipoint root");
        };

        // Test every root regime as coherent vectors (forcing nested SIMD frames + nested Lut16)
        // plus a mixed root regime hitting multiple branches in the same SIMD chunk.
        let root_regimes: [(&str, Vec<f32>); 8] = [
            ("left_endpoint_nonzero_deriv", vec![-2.5; n]),
            ("interval_first_eq_1_wait_lr", vec![-0.5; n]),
            ("interval_wait_left_const", vec![0.5; n]),
            ("interval_const_wait_right_lut16", vec![1.5; n]),
            ("interval_lut16_unsorted", vec![2.5; n]),
            ("interval_unsorted_nan_knot", vec![3.5; n]),
            ("right_endpoint_nonzero_deriv", vec![7.0; n]),
            (
                "mixed_root_with_boundaries_and_nan",
                (0..n)
                    .map(|i| match i % 9 {
                        0 => -1.5,
                        1 => -1.0,
                        2 => -0.25,
                        3 => 0.0,
                        4 => 1.5,
                        5 => 2.5,
                        6 => 5.0,
                        7 => f32::INFINITY,
                        _ => f32::NAN,
                    })
                    .collect(),
            ),
        ];

        for (label, c0) in root_regimes {
            let expected: Vec<f32> = (0..n)
                .map(|i| {
                    wrapper
                        .sample(&mut |id| Ok(if id == 0 { c0[i] } else { child_probe[i] }))
                        .unwrap()
                })
                .collect();
            let slices: [&[f32]; 2] = [&c0, &child_probe];
            horizon_simd::testing::assert_all_isas_bit_exact(
                &format!("nested_{label}"),
                Some(&expected),
                |isa| {
                    let mut out = vec![0.0_f32; n];
                    eval_volume_infallible_isa(
                        isa,
                        &sampler.compiled,
                        compiled_root,
                        &slices,
                        &mut out,
                        0,
                    );
                    out
                },
            );
        }
    }
}
