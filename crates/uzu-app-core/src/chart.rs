use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ChartValidationError {
    #[error("chart titles and labels must contain 1 to 200 non-whitespace characters")]
    InvalidText,
    #[error("a chart must have 1 to 8 datasets")]
    InvalidDatasetCount,
    #[error("scatter and bubble charts use x/y points, not category labels")]
    UnexpectedLabels,
    #[error("this chart type requires 1 to 500 category labels")]
    InvalidLabels,
    #[error("each dataset must have 1 to 500 data points")]
    InvalidPointCount,
    #[error("a chart must have at most 2,000 data points")]
    TooManyPoints,
    #[error("each dataset must have one value per category label")]
    LabelCountMismatch,
    #[error("chart values and coordinates must be finite numbers")]
    NonFiniteValue,
    #[error("pie, doughnut, and polar area values must be nonnegative")]
    NegativeValue,
    #[error("bubble points require radius r from 0 to 100; scatter points omit r")]
    InvalidBubbleRadius,
    #[error("use numeric data for categorical charts and x/y points for scatter or bubble")]
    IncompatibleDatum,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ChartSpec {
    #[serde(rename = "type")]
    pub kind: ChartType,
    #[schemars(length(min = 1, max = 200))]
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<ChartHeight>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1, max = 500))]
    pub labels: Option<Vec<String>>,
    #[schemars(length(min = 1, max = 8))]
    pub datasets: Vec<ChartDataset>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1, max = 200))]
    pub x_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1, max = 200))]
    pub y_label: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum ChartType {
    Bar,
    Line,
    Scatter,
    Bubble,
    Pie,
    Doughnut,
    Radar,
    PolarArea,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ChartHeight {
    Small,
    Medium,
    Big,
}

impl ChartHeight {
    pub fn pixels(self) -> f32 {
        match self {
            Self::Small => 320.0,
            Self::Medium => 480.0,
            Self::Big => 640.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChartDataset {
    #[schemars(length(min = 1, max = 200))]
    pub label: String,
    #[schemars(length(min = 1, max = 500))]
    pub data: Vec<ChartDatum>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ChartDatum {
    Number(f64),
    Point(ChartPoint),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChartPoint {
    pub x: f64,
    pub y: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0, max = 100))]
    pub r: Option<f64>,
}

impl ChartSpec {
    pub fn validate(&self) -> Result<(), ChartValidationError> {
        validate_text(&self.title)?;
        for text in self.x_label.iter().chain(self.y_label.iter()) {
            validate_text(text)?;
        }
        if !(1..=8).contains(&self.datasets.len()) {
            return Err(ChartValidationError::InvalidDatasetCount);
        }
        let point_chart = matches!(self.kind, ChartType::Scatter | ChartType::Bubble);
        if point_chart {
            if self.labels.is_some() {
                return Err(ChartValidationError::UnexpectedLabels);
            }
        } else {
            let labels = self.labels.as_ref().ok_or(ChartValidationError::InvalidLabels)?;
            if !(1..=500).contains(&labels.len()) {
                return Err(ChartValidationError::InvalidLabels);
            }
            for label in labels {
                validate_text(label)?;
            }
        }
        let mut total_points = 0usize;
        for dataset in &self.datasets {
            validate_text(&dataset.label)?;
            if !(1..=500).contains(&dataset.data.len()) {
                return Err(ChartValidationError::InvalidPointCount);
            }
            total_points += dataset.data.len();
            if total_points > 2_000 {
                return Err(ChartValidationError::TooManyPoints);
            }
            if let Some(labels) = &self.labels
                && dataset.data.len() != labels.len()
            {
                return Err(ChartValidationError::LabelCountMismatch);
            }
            for datum in &dataset.data {
                match datum {
                    ChartDatum::Number(value) if !point_chart => {
                        if !value.is_finite() {
                            return Err(ChartValidationError::NonFiniteValue);
                        }
                        if matches!(self.kind, ChartType::Pie | ChartType::Doughnut | ChartType::PolarArea)
                            && *value < 0.0
                        {
                            return Err(ChartValidationError::NegativeValue);
                        }
                    },
                    ChartDatum::Point(point) if point_chart => {
                        if !point.x.is_finite() || !point.y.is_finite() {
                            return Err(ChartValidationError::NonFiniteValue);
                        }
                        match (self.kind, point.r) {
                            (ChartType::Scatter, None) => {},
                            (ChartType::Bubble, Some(r)) if r.is_finite() && (0.0..=100.0).contains(&r) => {},
                            _ => return Err(ChartValidationError::InvalidBubbleRadius),
                        }
                    },
                    _ => return Err(ChartValidationError::IncompatibleDatum),
                }
            }
        }
        Ok(())
    }

    pub fn height_px(&self) -> f32 {
        self.height.unwrap_or(ChartHeight::Medium).pixels()
    }
}

fn validate_text(text: &str) -> Result<(), ChartValidationError> {
    if text.trim().is_empty() || text.chars().count() > 200 {
        Err(ChartValidationError::InvalidText)
    } else {
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChartTable {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

pub fn chart_table(chart: &ChartSpec) -> ChartTable {
    if matches!(chart.kind, ChartType::Scatter | ChartType::Bubble) {
        let is_bubble = chart.kind == ChartType::Bubble;
        let mut headers = vec![
            "Series".to_string(),
            chart.x_label.clone().unwrap_or_else(|| "X".to_string()),
            chart.y_label.clone().unwrap_or_else(|| "Y".to_string()),
        ];
        if is_bubble {
            headers.push("Radius (px)".to_string());
        }
        let mut rows = Vec::new();
        for dataset in &chart.datasets {
            for datum in &dataset.data {
                if let ChartDatum::Point(point) = datum {
                    let mut row = vec![dataset.label.clone(), point.x.to_string(), point.y.to_string()];
                    if is_bubble {
                        row.push(point.r.unwrap_or(0.0).to_string());
                    }
                    rows.push(row);
                }
            }
        }
        return ChartTable {
            headers,
            rows,
        };
    }

    let mut headers = vec![chart.x_label.clone().unwrap_or_else(|| "Category".to_string())];
    for dataset in &chart.datasets {
        if let Some(y_label) = &chart.y_label {
            headers.push(format!("{} ({y_label})", dataset.label));
        } else {
            headers.push(dataset.label.clone());
        }
    }
    let labels = chart.labels.as_deref().unwrap_or(&[]);
    let rows = labels
        .iter()
        .enumerate()
        .map(|(idx, label)| {
            let mut row = vec![label.clone()];
            for dataset in &chart.datasets {
                let cell = match dataset.data.get(idx) {
                    Some(ChartDatum::Number(v)) => v.to_string(),
                    _ => String::new(),
                };
                row.push(cell);
            }
            row
        })
        .collect();
    ChartTable {
        headers,
        rows,
    }
}

fn escape_markdown_cell(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\r' => {},
            '\n' => out.push_str("<br>"),
            '\\' | '`' | '*' | '_' | '[' | ']' | '{' | '}' | '|' => {
                out.push('\\');
                out.push(ch);
            },
            other => out.push(other),
        }
    }
    out
}

pub fn chart_to_markdown(chart: &ChartSpec) -> String {
    let table = chart_table(chart);
    let format_row = |cells: &[String]| -> String {
        let escaped: Vec<String> = cells.iter().map(|cell| escape_markdown_cell(cell)).collect();
        format!("| {} |", escaped.join(" | "))
    };
    let divider: Vec<String> = table.headers.iter().map(|_| "---".to_string()).collect();
    let mut lines = vec![
        format!("**{}**", escape_markdown_cell(&chart.title)),
        String::new(),
        format_row(&table.headers),
        format_row(&divider),
    ];
    for row in &table.rows {
        lines.push(format_row(row));
    }
    lines.join("\n")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedChartPoint {
    pub x: f32,
    pub y: f32,
    pub r: f32,
    pub label: String,
    pub value_label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedChartSeries {
    pub label: String,
    pub color_index: usize,
    pub points: Vec<NormalizedChartPoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedPieSlice {
    pub label: String,
    pub color_index: usize,
    pub start_angle_rad: f32,
    pub sweep_angle_rad: f32,
    pub fraction: f32,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedChartGeometry {
    pub kind: ChartType,
    pub y_min: f64,
    pub y_max: f64,
    pub series: Vec<NormalizedChartSeries>,
    pub slices: Vec<NormalizedPieSlice>,
}

pub fn normalize_chart_geometry(chart: &ChartSpec) -> NormalizedChartGeometry {
    if matches!(chart.kind, ChartType::Pie | ChartType::Doughnut | ChartType::PolarArea) {
        let labels = chart.labels.as_deref().unwrap_or(&[]);
        let values: Vec<f64> = chart
            .datasets
            .first()
            .map(|ds| {
                ds.data
                    .iter()
                    .map(|d| match d {
                        ChartDatum::Number(v) => v.max(0.0),
                        _ => 0.0,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let total: f64 = values.iter().sum();
        let denom = if total > 0.0 {
            total
        } else {
            1.0
        };
        let mut angle = -std::f32::consts::FRAC_PI_2;
        let slices = values
            .into_iter()
            .enumerate()
            .map(|(idx, value)| {
                let fraction = (value / denom) as f32;
                let sweep = fraction * std::f32::consts::TAU;
                let slice = NormalizedPieSlice {
                    label: labels.get(idx).cloned().unwrap_or_default(),
                    color_index: idx,
                    start_angle_rad: angle,
                    sweep_angle_rad: sweep,
                    fraction,
                    value,
                };
                angle += sweep;
                slice
            })
            .collect();
        return NormalizedChartGeometry {
            kind: chart.kind,
            y_min: 0.0,
            y_max: total,
            series: Vec::new(),
            slices,
        };
    }

    if matches!(chart.kind, ChartType::Scatter | ChartType::Bubble) {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for ds in &chart.datasets {
            for d in &ds.data {
                if let ChartDatum::Point(p) = d {
                    min_x = min_x.min(p.x);
                    max_x = max_x.max(p.x);
                    min_y = min_y.min(p.y);
                    max_y = max_y.max(p.y);
                }
            }
        }
        let span_x = (max_x - min_x).max(1e-6);
        let span_y = (max_y - min_y).max(1e-6);
        let series = chart
            .datasets
            .iter()
            .enumerate()
            .map(|(color_index, ds)| NormalizedChartSeries {
                label: ds.label.clone(),
                color_index,
                points: ds
                    .data
                    .iter()
                    .filter_map(|d| match d {
                        ChartDatum::Point(p) => Some(NormalizedChartPoint {
                            x: ((p.x - min_x) / span_x) as f32,
                            y: (1.0 - (p.y - min_y) / span_y) as f32,
                            r: p.r.unwrap_or(4.0) as f32,
                            label: ds.label.clone(),
                            value_label: format!("({}, {})", p.x, p.y),
                        }),
                        _ => None,
                    })
                    .collect(),
            })
            .collect();
        return NormalizedChartGeometry {
            kind: chart.kind,
            y_min: min_y,
            y_max: max_y,
            series,
            slices: Vec::new(),
        };
    }

    let mut min_y = 0.0_f64;
    let mut max_y = f64::NEG_INFINITY;
    for ds in &chart.datasets {
        for d in &ds.data {
            if let ChartDatum::Number(v) = d {
                min_y = min_y.min(*v);
                max_y = max_y.max(*v);
            }
        }
    }
    if !max_y.is_finite() {
        max_y = 1.0;
    }
    let span = (max_y - min_y).max(1e-6);
    let labels = chart.labels.as_deref().unwrap_or(&[]);
    let n = labels.len().max(1);
    let series = chart
        .datasets
        .iter()
        .enumerate()
        .map(|(color_index, ds)| NormalizedChartSeries {
            label: ds.label.clone(),
            color_index,
            points: ds
                .data
                .iter()
                .enumerate()
                .map(|(idx, d)| {
                    let v = match d {
                        ChartDatum::Number(v) => *v,
                        _ => 0.0,
                    };
                    let x = if n == 1 {
                        0.5
                    } else {
                        idx as f32 / (n - 1) as f32
                    };
                    NormalizedChartPoint {
                        x,
                        y: (1.0 - (v - min_y) / span) as f32,
                        r: 4.0,
                        label: labels.get(idx).cloned().unwrap_or_default(),
                        value_label: v.to_string(),
                    }
                })
                .collect(),
        })
        .collect();

    NormalizedChartGeometry {
        kind: chart.kind,
        y_min: min_y,
        y_max: max_y,
        series,
        slices: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use crate::chart::{
        ChartDataset, ChartDatum, ChartHeight, ChartSpec, ChartType, chart_to_markdown, normalize_chart_geometry,
    };

    #[test]
    fn chart_spec_validates_and_converts_to_markdown() {
        let chart = ChartSpec {
            kind: ChartType::Bar,
            title: "Sales".to_string(),
            height: None,
            labels: Some(vec!["Q1".to_string(), "Q2".to_string()]),
            datasets: vec![ChartDataset {
                label: "Revenue".to_string(),
                data: vec![ChartDatum::Number(10.0), ChartDatum::Number(20.0)],
            }],
            x_label: None,
            y_label: Some("USD".to_string()),
        };
        chart.validate().unwrap();
        let md = chart_to_markdown(&chart);
        assert!(md.contains("**Sales**"));
        assert!(md.contains("| Category | Revenue (USD) |"));
        assert!(md.contains("| Q2 | 20 |"));
    }

    #[test]
    fn normalized_geometry_computes_bar_and_pie_bounds() {
        let pie = ChartSpec {
            kind: ChartType::Pie,
            title: "Share".to_string(),
            height: Some(ChartHeight::Small),
            labels: Some(vec!["A".to_string(), "B".to_string()]),
            datasets: vec![ChartDataset {
                label: "Share".to_string(),
                data: vec![ChartDatum::Number(25.0), ChartDatum::Number(75.0)],
            }],
            x_label: None,
            y_label: None,
        };
        let geom = normalize_chart_geometry(&pie);
        assert_eq!(geom.slices.len(), 2);
        assert!((geom.slices[0].fraction - 0.25).abs() < 1e-4);
        assert!((geom.slices[1].fraction - 0.75).abs() < 1e-4);
    }
}
