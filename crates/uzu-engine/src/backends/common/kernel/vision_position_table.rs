use crate::backends::common::gpu_types::vision::BilinearTap;

/// `index`-th of `count` points spread evenly over `[0, side - 1]`, computed as `torch.linspace` does:
/// the first half steps up from 0, the second half steps down from `side - 1`
fn linspace(
    index: u32,
    count: u32,
    side: u32,
) -> f32 {
    if count <= 1 {
        return 0.0;
    }

    let end = (side - 1) as f32;
    let step = end / (count - 1) as f32;
    if index < count / 2 {
        index as f32 * step
    } else {
        end - (count - index - 1) as f32 * step
    }
}

/// Where the `index`-th of `count` patches along an axis falls in a table of `side` cells, in table cell indices
///
/// Example: count = 4, side = 2 (cell i of the table is centered at i):
///   align_corners = true:   0, 1/3, 2/3, 1         — the first and the last patch match the corner cells
///   align_corners = false:  -1/4, 1/4, 3/4, 5/4    — both grids cover the same area, patches keep their centers;
///                           without zero_padding, points beyond the edge cell centers then move to these centers:
///                           0, 1/4, 3/4, 1
fn table_coordinate(
    index: u32,
    count: u32,
    side: u32,
    align_corners: bool,
    zero_padding: bool,
) -> f32 {
    if align_corners {
        return linspace(index, count, side);
    }

    let center = (index as f32 + 0.5) * side as f32 / count as f32 - 0.5;
    if zero_padding {
        center
    } else {
        center.clamp(0.0, (side - 1) as f32)
    }
}

/// Table cells and their weights for each of `count` patches along one axis, as `VisionPositionEmbedding` reads them.
///
/// - `side`: cells of the position table along the axis
/// - `align_corners`: how patches map to table cells, see `table_coordinate`
/// - `zero_padding`: table cells beyond the edges are zeros instead of copies of the edge cells
pub fn position_taps(
    count: u32,
    side: u32,
    align_corners: bool,
    zero_padding: bool,
) -> Box<[BilinearTap]> {
    let last = side as i32 - 1;
    (0..count)
        .map(|index| {
            let coordinate = table_coordinate(index, count, side, align_corners, zero_padding);
            let floor = coordinate.floor() as i32;
            let fraction = coordinate - floor as f32;
            // The closer a patch is to a cell, the greater the cell's weight; cells outside the table get zero weight
            let weight = |cell: i32, weight: f32| {
                if (0..=last).contains(&cell) {
                    weight
                } else {
                    0.0
                }
            };
            BilinearTap {
                cells: [floor, floor + 1].map(|cell| cell.clamp(0, last) as u32),
                weights: [weight(floor, 1.0 - fraction), weight(floor + 1, fraction)],
            }
        })
        .collect()
}
