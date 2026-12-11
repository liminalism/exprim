//! CIE colorimetric coordinates, white points, Bradford chromatic adaptation,
//! sRGB transfer functions, colour-difference metrics, and raster statistics.

pub mod metrics;
pub mod raster;

use std::marker::PhantomData;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    NonFinite,
    InvalidParameter,
    UndefinedChromaticity,
    InvalidRaster,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

fn finite(x: f64) -> Result<f64, Error> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::NonFinite)
    }
}

pub trait WhitePoint: Copy {
    const XYZ: [f64; 3];
}

macro_rules! white {
    ($name:ident,$xyz:expr) => {
        #[derive(Clone, Copy, Debug)]
        pub struct $name;
        impl WhitePoint for $name {
            const XYZ: [f64; 3] = $xyz;
        }
    };
}

white!(CieD50, [0.96422, 1., 0.82521]);
white!(IccD50, [0.9642, 1., 0.8249]);
white!(D65, [0.95047, 1., 1.08883]);

macro_rules! coordinates {
    ($name:ident,$a:ident,$b:ident,$c:ident) => {
        #[derive(Clone, Copy, Debug)]
        pub struct $name<W: WhitePoint> {
            $a: f64,
            $b: f64,
            $c: f64,
            white: PhantomData<W>,
        }
        impl<W: WhitePoint> $name<W> {
            pub fn new($a: f64, $b: f64, $c: f64) -> Result<Self, Error> {
                Ok(Self {
                    $a: finite($a)?,
                    $b: finite($b)?,
                    $c: finite($c)?,
                    white: PhantomData,
                })
            }
            pub fn components(self) -> [f64; 3] {
                [self.$a, self.$b, self.$c]
            }
        }
    };
}

coordinates!(Xyz, x, y, z);
coordinates!(Lab, l, a, b);
coordinates!(Lch, l, c, h);
coordinates!(XyY, x, y, luminance);

impl<W: WhitePoint> Lab<W> {
    pub fn to_lch(self) -> Result<Lch<W>, Error> {
        Lch::new(
            self.l,
            self.a.hypot(self.b),
            self.b.atan2(self.a).to_degrees().rem_euclid(360.),
        )
    }
}

impl<W: WhitePoint> Lch<W> {
    pub fn to_lab(self) -> Result<Lab<W>, Error> {
        let (s, c) = self.h.to_radians().sin_cos();
        Lab::new(self.l, self.c * c, self.c * s)
    }
}

impl<W: WhitePoint> Xyz<W> {
    pub fn to_xyy(self) -> Result<XyY<W>, Error> {
        let sum = finite(self.x + self.y + self.z)?;
        if sum == 0. {
            return Err(Error::UndefinedChromaticity);
        }
        XyY::new(self.x / sum, self.y / sum, self.y)
    }

    pub fn to_lab(self) -> Result<Lab<W>, Error> {
        let [x, y, z] = W::XYZ;
        let (fx, fy, fz) = (lab_f(self.x / x), lab_f(self.y / y), lab_f(self.z / z));
        Lab::new(116. * fy - 16., 500. * (fx - fy), 200. * (fy - fz))
    }

    pub fn adapt<T: WhitePoint>(self) -> Result<Xyz<T>, Error> {
        Xyz::<T>::adapt_from(self.components(), W::XYZ)
    }

    /// Adapt XYZ from an authored reference white to this type's white point.
    pub fn adapt_from(xyz: [f64; 3], white: [f64; 3]) -> Result<Self, Error> {
        if white.iter().any(|n| !n.is_finite() || *n <= 0.0) {
            return Err(Error::InvalidParameter);
        }
        let s = mul(BRADFORD, white);
        let t = mul(BRADFORD, W::XYZ);
        let v = mul(BRADFORD, xyz);
        let [x, y, z] = mul(BRADFORD_INV, std::array::from_fn(|i| v[i] * t[i] / s[i]));
        Self::new(x, y, z)
    }
}

impl<W: WhitePoint> XyY<W> {
    pub fn to_xyz(self) -> Result<Xyz<W>, Error> {
        if self.y == 0. {
            return Err(Error::UndefinedChromaticity);
        }
        let k = self.luminance / self.y;
        Xyz::new(self.x * k, self.luminance, (1. - self.x - self.y) * k)
    }
}

impl<W: WhitePoint> Lab<W> {
    pub fn to_xyz(self) -> Result<Xyz<W>, Error> {
        let fy = (self.l + 16.) / 116.;
        let [x, y, z] = W::XYZ;
        Xyz::new(
            x * lab_f_inv(fy + self.a / 500.),
            y * lab_f_inv(fy),
            z * lab_f_inv(fy - self.b / 200.),
        )
    }
}

pub fn srgb_decode(x: f64) -> Result<f64, Error> {
    finite(if x.abs() <= 0.04045 {
        x / 12.92
    } else {
        x.signum() * ((x.abs() + 0.055) / 1.055).powf(2.4)
    })
}

pub fn srgb_encode(x: f64) -> Result<f64, Error> {
    finite(if x.abs() <= 0.0031308 {
        12.92 * x
    } else {
        x.signum() * (1.055 * x.abs().powf(1. / 2.4) - 0.055)
    })
}

const KAPPA: f64 = 24389.0 / 27.0;

fn lab_f(t: f64) -> f64 {
    if t > EPSILON {
        t.cbrt()
    } else {
        (KAPPA * t + 16.0) / 116.0
    }
}

fn lab_f_inv(t: f64) -> f64 {
    if t > DELTA {
        t.powi(3)
    } else {
        3.0 * DELTA.powi(2) * (t - 4.0 / 29.0)
    }
}

pub const BRADFORD: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

pub const BRADFORD_INV: [[f64; 3]; 3] = [
    [0.9869929055, -0.1470542564, 0.1599626517],
    [0.4323052697, 0.5183602715, 0.0492912282],
    [-0.0085286646, 0.0400428217, 0.9684866958],
];

/// Compute the 3x3 Bradford chromatic adaptation matrix mapping `src_white -> dst_white`.
pub fn bradford_matrix(src_white: [f64; 3], dst_white: [f64; 3]) -> Result<[[f64; 3]; 3], Error> {
    if src_white.iter().any(|v| !v.is_finite() || *v <= 0.0)
        || dst_white.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(Error::InvalidParameter);
    }
    let src_cone = mul(BRADFORD, src_white);
    let dst_cone = mul(BRADFORD, dst_white);
    if src_cone.iter().any(|v| !v.is_finite() || v.abs() <= 1e-12)
        || dst_cone.iter().any(|v| !v.is_finite() || v.abs() <= 1e-12)
    {
        return Err(Error::InvalidParameter);
    }
    let scale = [
        dst_cone[0] / src_cone[0],
        dst_cone[1] / src_cone[1],
        dst_cone[2] / src_cone[2],
    ];
    let mut out = [[0.0; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, slot) in row.iter_mut().enumerate() {
            let sum = BRADFORD_INV[r][0] * scale[0] * BRADFORD[0][c]
                + BRADFORD_INV[r][1] * scale[1] * BRADFORD[1][c]
                + BRADFORD_INV[r][2] * scale[2] * BRADFORD[2][c];
            *slot = finite(sum)?;
        }
    }
    Ok(out)
}

pub fn mul(m: Mat3, v: Vec3) -> Vec3 {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

const DELTA: f64 = 6. / 29.;
const EPSILON: f64 = 216. / 24389.;
type Mat3 = [[f64; 3]; 3];
type Vec3 = [f64; 3];

/// Encoded sRGB bytes, transformed using the sRGB D65 primary matrix.
pub fn srgb8_lab(rgb: [u8; 3]) -> Result<Lab<D65>, Error> {
    let [r, g, b] = rgb.map(|v| f64::from(v) / 255.);
    let [x, y, z] = mul(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        [srgb_decode(r)?, srgb_decode(g)?, srgb_decode(b)?],
    );
    Xyz::new(x, y, z)?.to_lab()
}
