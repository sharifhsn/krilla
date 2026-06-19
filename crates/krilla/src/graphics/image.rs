//! Creating and using bitmap images.
//!
//! krilla allows you to add bitmap images to your PDF very easily.
//! The currently supported formats include
//! - PNG
//! - JPG
//! - GIF
//! - WEBP
//! - Custom image formats via [`CustomImage`]

use std::fmt::{Debug, Formatter};
use std::hash::{Hash, Hasher};
use std::io::Cursor;
use std::ops::DerefMut;
use std::sync::Arc;

use pdf_writer::{Finish, Name, Ref};
use png::{BitDepth, ColorType, Transformations};
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::JpegDecoder;

use crate::chunk_container::ChunkContainer;
use crate::configure::ValidationError;
use crate::error::KrillaError;
use crate::graphics::color::DEVICE_GRAY;
use crate::graphics::color::{cmyk, luma, rgb};
use crate::graphics::icc::{GenericICCProfile, ICCBasedColorSpace, ICCProfile};
use crate::serialize::SerializeContext;
use crate::stream::{deflate_encode, FilterStreamBuilder, Predictor};
use crate::util::{set_colorspace, Deferred, NameExt, SipHashable};
use crate::Data;

/// The number of bits per color component.
#[derive(Debug, Hash, Eq, PartialEq, Copy, Clone)]
pub enum BitsPerComponent {
    /// One bit per component.
    One,
    /// Two bits per component.
    Two,
    /// Four bits per component.
    Four,
    /// Eight bits per component.
    Eight,
    /// Sixteen bits per component.
    Sixteen,
}

impl BitsPerComponent {
    fn as_u8(&self) -> u8 {
        match self {
            BitsPerComponent::One => 1,
            BitsPerComponent::Two => 2,
            BitsPerComponent::Four => 4,
            BitsPerComponent::Eight => 8,
            BitsPerComponent::Sixteen => 16,
        }
    }
}

/// The color space of the image.
#[derive(Debug, Hash, Eq, PartialEq, Copy, Clone)]
pub enum ImageColorspace {
    /// The RGB color space.
    Rgb,
    /// The luma color space.
    Luma,
    /// The CMYK color space.
    Cmyk,
}

impl ImageColorspace {
    fn num_components(&self) -> u8 {
        match self {
            ImageColorspace::Luma => 1,
            ImageColorspace::Rgb => 3,
            ImageColorspace::Cmyk => 4,
        }
    }

    fn matches_icc_profile(&self, profile: &GenericICCProfile) -> bool {
        match self {
            ImageColorspace::Rgb => matches!(profile, GenericICCProfile::Rgb(_)),
            ImageColorspace::Luma => matches!(profile, GenericICCProfile::Luma(_)),
            ImageColorspace::Cmyk => matches!(profile, GenericICCProfile::Cmyk(_)),
        }
    }
}

impl TryFrom<ColorSpace> for ImageColorspace {
    type Error = ();

    fn try_from(value: ColorSpace) -> Result<Self, Self::Error> {
        match value {
            ColorSpace::RGB => Ok(ImageColorspace::Rgb),
            ColorSpace::RGBA => Ok(ImageColorspace::Rgb),
            ColorSpace::YCbCr => Ok(ImageColorspace::Rgb),
            ColorSpace::Luma => Ok(ImageColorspace::Luma),
            ColorSpace::LumaA => Ok(ImageColorspace::Luma),
            ColorSpace::YCCK => Ok(ImageColorspace::Cmyk),
            ColorSpace::CMYK => Ok(ImageColorspace::Cmyk),
            _ => Err(()),
        }
    }
}

struct SampledRepr {
    color_channel: Vec<u8>,
    alpha_channel: Option<Vec<u8>>,
    bits_per_component: BitsPerComponent,
}

struct JpegRepr {
    data: Data,
    bits_per_component: BitsPerComponent,
    invert_cmyk: bool,
}

/// A PNG embedded losslessly via passthrough: the raw IDAT zlib stream is
/// handed to the PDF reader as `/FlateDecode` data with a PNG predictor, so the
/// pixels are never decoded or re-encoded.
struct PngRepr {
    /// The concatenated, still-compressed IDAT data (a zlib stream).
    data: Vec<u8>,
    /// Number of color components per pixel as seen by the predictor: 1 for
    /// grayscale and for palette indices, 3 for RGB.
    colors: u8,
    /// The image width in pixels (the predictor's `/Columns`).
    columns: u32,
    bits_per_component: BitsPerComponent,
    /// For palette (indexed) PNGs, the `PLTE` lookup table (RGB triples). The
    /// image samples are indices into it, written as an `/Indexed` color space.
    /// `None` for grayscale/RGB, which use a device color space.
    palette: Option<Vec<u8>>,
}

/// An alpha PNG embedded by de-interleaving its filtered scanlines into a color
/// image plus a soft mask, without un-filtering the pixels (see
/// `png_deinterleave_alpha`). Both streams are already deflated and still carry
/// PNG-filtered data, so they're emitted with `/Predictor 15`.
struct PngAlphaRepr {
    /// Deflated, still-filtered color stream (grayscale or RGB).
    color: Vec<u8>,
    /// Deflated, still-filtered alpha stream (the soft mask).
    alpha: Vec<u8>,
    /// Number of color components: 1 (grayscale) or 3 (RGB).
    colors: u8,
    /// Image width in pixels (the predictor's `/Columns`).
    columns: u32,
}

enum Repr {
    Sampled(SampledRepr),
    Jpeg(JpegRepr),
    Png(PngRepr),
    PngAlpha(PngAlphaRepr),
}

impl Repr {
    fn bits_per_component(&self) -> BitsPerComponent {
        match self {
            Repr::Sampled(s) => s.bits_per_component,
            Repr::Jpeg(j) => j.bits_per_component,
            Repr::Png(p) => p.bits_per_component,
            // Alpha passthrough only handles 8-bit images.
            Repr::PngAlpha(_) => BitsPerComponent::Eight,
        }
    }
}

/// A trait for custom images, which you can use if the
/// current methods provided by krilla (JPEG/PNG/WEBP/GIF) images
/// are not suitable for your own purpose.
///
/// Note that a struct implementing this trait should be cheap to
/// hash and clone, otherwise performance might be bad!
pub trait CustomImage: Hash + Clone + Send + Sync + 'static {
    /// Return the raw bytes of the color channel.
    fn color_channel(&self) -> &[u8];
    /// Return the raw bytes of the alpha channel, if available.
    fn alpha_channel(&self) -> Option<&[u8]>;
    /// Return the bits per component of the image.
    fn bits_per_component(&self) -> BitsPerComponent;
    /// Return the dimensions of the image.
    fn size(&self) -> (u32, u32);
    /// Return the ICC profile of the image, if available.
    fn icc_profile(&self) -> Option<&[u8]>;
    /// Return the color space of the image.
    fn color_space(&self) -> ImageColorspace;
}

struct ImageMetadata {
    size: (u32, u32),
    color_space: ImageColorspace,
    has_alpha: bool,
    bits_per_component: BitsPerComponent,
    icc: Option<GenericICCProfile>,
}

struct ImageRepr {
    inner: Deferred<Result<Repr, String>>,
    metadata: ImageMetadata,
    sip: u128,
    interpolate: bool,
}

impl ImageRepr {
    fn size(&self) -> (u32, u32) {
        self.metadata.size
    }

    fn icc(&self) -> Option<GenericICCProfile> {
        self.metadata.icc.clone()
    }

    fn color_space(&self) -> ImageColorspace {
        self.metadata.color_space
    }
}

impl Debug for ImageRepr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "ImageRepr {{..}}")
    }
}

impl Hash for ImageRepr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.sip.hash(state);
    }
}

impl PartialEq for ImageRepr {
    fn eq(&self, other: &Self) -> bool {
        self.sip == other.sip
    }
}

impl Eq for ImageRepr {}

/// A bitmap image.
///
/// This type is cheap to hash and clone, but expensive to create.
#[derive(Debug, Hash, Eq, PartialEq, Clone)]
pub struct Image(Arc<ImageRepr>);

impl Image {
    /// Create a new bitmap image from a `.png` file.
    pub fn from_png(data: Data, interpolate: bool) -> Result<Image, String> {
        let hash = data.as_ref().sip_hash();
        let metadata = png_metadata(data.as_ref())?;

        // Embed eligible PNGs losslessly without decoding (see `png_passthrough`).
        // The metadata computed above matches such PNGs exactly, since they need
        // no expansion. Everything else is decoded as before.
        let inner = png_inner(data, metadata.icc.is_none());

        Ok(Self(Arc::new(ImageRepr {
            inner,
            metadata,
            sip: hash,
            interpolate,
        })))
    }

    /// Create a new bitmap image from a `.png` file with a custom ICC profile.
    #[doc(hidden)]
    pub fn from_png_with_icc(
        data: Data,
        icc_profile: Option<Data>,
        interpolate: bool,
    ) -> Result<Image, String> {
        let hash = data.as_ref().sip_hash();
        let mut metadata = png_metadata(data.as_ref())?;
        metadata.icc =
            icc_profile.and_then(|d| get_icc_profile_type(d.as_ref(), metadata.color_space));

        let inner = png_inner(data, metadata.icc.is_none());

        Ok(Self(Arc::new(ImageRepr {
            inner,
            metadata,
            sip: hash,
            interpolate,
        })))
    }

    /// Create a new bitmap image from a `.jpg` file.
    pub fn from_jpeg(data: Data, interpolate: bool) -> Result<Image, String> {
        let hash = data.as_ref().sip_hash();
        let metadata = jpeg_metadata(data.as_ref())?;

        Ok(Self(Arc::new(ImageRepr {
            inner: Deferred::new(move || decode_jpeg(data)),
            metadata,
            sip: hash,
            interpolate,
        })))
    }

    /// Create a new bitmap image from a `.jpg` file with custom ICC profile.
    #[doc(hidden)]
    pub fn from_jpeg_with_icc(
        data: Data,
        icc_profile: Option<Data>,
        interpolate: bool,
    ) -> Result<Image, String> {
        let hash = data.as_ref().sip_hash();
        let mut metadata = jpeg_metadata(data.as_ref())?;
        let icc_profile =
            icc_profile.and_then(|d| get_icc_profile_type(d.as_ref(), metadata.color_space));
        metadata.icc = icc_profile;

        Ok(Self(Arc::new(ImageRepr {
            inner: Deferred::new(move || decode_jpeg(data)),
            metadata,
            sip: hash,
            interpolate,
        })))
    }

    /// Create a new bitmap image from a `.gif` file.
    pub fn from_gif(data: Data, interpolate: bool) -> Result<Image, String> {
        let hash = data.as_ref().sip_hash();
        let metadata = gif_metadata(data.as_ref())?;

        Ok(Self(Arc::new(ImageRepr {
            inner: Deferred::new(move || decode_gif(data)),
            metadata,
            sip: hash,
            interpolate,
        })))
    }

    /// Create a new bitmap image from a `.webp` file.
    ///
    /// Returns `None` if krilla was unable to parse the file.
    pub fn from_webp(data: Data, interpolate: bool) -> Result<Image, String> {
        let hash = data.as_ref().sip_hash();
        let metadata = webp_metadata(data.as_ref())?;

        Ok(Self(Arc::new(ImageRepr {
            inner: Deferred::new(move || decode_webp(data)),
            metadata,
            sip: hash,
            interpolate,
        })))
    }

    /// Create a new image from a custom image.
    ///
    /// Panics if the dimensions of the image and the length of the
    /// data doesn't match.
    pub fn from_custom<T: CustomImage>(image: T, interpolate: bool) -> Result<Image, String> {
        let hash = (image.clone(), interpolate).sip_hash();
        let metadata = ImageMetadata {
            size: image.size(),
            color_space: image.color_space(),
            has_alpha: image.alpha_channel().is_some(),
            bits_per_component: image.bits_per_component(),
            icc: image
                .icc_profile()
                .and_then(|d| get_icc_profile_type(d, image.color_space())),
        };

        Ok(Self(Arc::new(ImageRepr {
            inner: Deferred::new(move || {
                let bytes_per_component = (image.bits_per_component().as_u8() / 8) as u32;
                let color_channel_len = bytes_per_component
                    * image.color_space().num_components() as u32
                    * metadata.size.0
                    * metadata.size.1;
                let color_channel = image.color_channel();
                assert_eq!(color_channel.len(), color_channel_len as usize);

                let alpha_channel_len = bytes_per_component * metadata.size.0 * metadata.size.1;
                let alpha_channel = image.alpha_channel();
                if let Some(alpha_channel) = alpha_channel {
                    assert_eq!(alpha_channel.len(), alpha_channel_len as usize);
                }

                Ok(Repr::Sampled(SampledRepr {
                    color_channel: deflate_encode(color_channel),
                    alpha_channel: image.alpha_channel().map(deflate_encode),
                    bits_per_component: image.bits_per_component(),
                }))
            }),
            metadata,
            sip: hash,
            interpolate,
        })))
    }

    /// Create a new RGB image from raw RGBA pixels.
    pub fn from_rgba8(data: Vec<u8>, width: u32, height: u32) -> Self {
        let hash = data.sip_hash();
        let metadata = ImageMetadata {
            has_alpha: true,
            size: (width, height),
            bits_per_component: BitsPerComponent::Eight,
            color_space: ImageColorspace::Rgb,
            icc: None,
        };

        Self(Arc::new(ImageRepr {
            inner: Deferred::new(move || {
                let (color_channel, alpha_channel, bits_per_component) =
                    handle_u8_image(&data, ColorSpace::RGBA);

                Ok(Repr::Sampled(SampledRepr {
                    color_channel,
                    alpha_channel,
                    bits_per_component,
                }))
            }),
            metadata,
            sip: hash,
            interpolate: false,
        }))
    }

    /// Return the size of the image.
    pub fn size(&self) -> (u32, u32) {
        self.0.size()
    }

    fn icc(&self) -> Option<GenericICCProfile> {
        self.0.icc()
    }

    fn color_space(&self) -> ImageColorspace {
        self.0.color_space()
    }

    pub(crate) fn serialize(
        self,
        sc: &mut SerializeContext,
        chunk_container: &mut ChunkContainer,
        root_ref: Ref,
    ) {
        let soft_mask_id = self.0.metadata.has_alpha.then(|| {
            sc.register_validation_error(ValidationError::Transparency(sc.location));
            sc.new_ref()
        });

        let icc_ref = self.icc().and_then(|ic| {
            if sc
                .serialize_settings()
                .pdf_version()
                .supports_icc(ic.metadata())
                && self.color_space().matches_icc_profile(&ic)
            {
                let ref_ = match ic {
                    GenericICCProfile::Luma(l) => {
                        sc.register_cacheable(chunk_container, ICCBasedColorSpace(l))
                    }
                    GenericICCProfile::Rgb(r) => {
                        sc.register_cacheable(chunk_container, ICCBasedColorSpace(r))
                    }
                    GenericICCProfile::Cmyk(c) => {
                        sc.register_cacheable(chunk_container, ICCBasedColorSpace(c))
                    }
                };

                Some(ref_)
            } else {
                // Don't embed ICC profiles from images if the current
                // PDF version does not support it.
                None
            }
        });

        if self.0.interpolate {
            sc.register_validation_error(ValidationError::ImageInterpolation(sc.location));
        }

        let serialize_settings = sc.serialize_settings().clone();

        let cs = {
            let cs = match self.color_space() {
                ImageColorspace::Rgb => {
                    rgb::color_space(sc.serialize_settings().no_device_cs).into()
                }
                ImageColorspace::Luma => {
                    luma::color_space(sc.serialize_settings().no_device_cs).into()
                }
                ImageColorspace::Cmyk => match cmyk::color_space(&sc.serialize_settings()) {
                    None => {
                        sc.register_validation_error(ValidationError::MissingCMYKProfile);
                        crate::color::DeviceColorSpace::Cmyk.into()
                    }
                    Some(cs) => cs.into(),
                },
            };

            sc.register_colorspace(chunk_container, cs)
        };

        let supports_bit_depth = sc
            .serialize_settings()
            .configuration
            .version()
            .supports_bit_depth(self.0.metadata.bits_per_component);
        let location = sc.location;
        let mut chunk = sc.new_chunk();

        let chunk = Deferred::new(move || {
            if !supports_bit_depth {
                return Err(KrillaError::SixteenBitImage(self.clone(), location));
            }

            let repr = self
                .0
                .inner
                .wait()
                .as_ref()
                .map_err(|e| KrillaError::Image(self.clone(), location, e.clone()))?;

            // Build the soft-mask stream. `Sampled` carries raw deflated alpha;
            // `PngAlpha` carries still-filtered alpha embedded with a predictor.
            let mask_stream = match repr {
                Repr::Sampled(sampled) => sampled
                    .alpha_channel
                    .as_ref()
                    .map(|d| FilterStreamBuilder::new_from_deflated(d).finish(&serialize_settings)),
                Repr::PngAlpha(p) => Some(
                    FilterStreamBuilder::new_from_png_idat(
                        &p.alpha,
                        Predictor { colors: 1, bits_per_component: 8, columns: p.columns },
                    )
                    .finish(&serialize_settings),
                ),
                // JPEG and passthrough PNG only reach this path when opaque.
                Repr::Jpeg(_) | Repr::Png(_) => None,
            };
            let alpha_mask = mask_stream.map(|mask_stream| {
                let soft_mask_id = soft_mask_id.unwrap();
                let mut s_mask = chunk.image_xobject(soft_mask_id, mask_stream.encoded_data());
                mask_stream.write_filters(s_mask.deref_mut().deref_mut());
                s_mask.width(self.size().0 as i32);
                s_mask.height(self.size().1 as i32);
                s_mask.pair(
                    Name(b"ColorSpace"),
                    // Mask color space must be device gray -- see Table 145.
                    DEVICE_GRAY.to_pdf_name(),
                );

                if self.0.interpolate {
                    s_mask.interpolate(true);
                }

                s_mask.bits_per_component(repr.bits_per_component().as_u8() as i32);
                soft_mask_id
            });

            let filter_stream = match repr {
                Repr::Sampled(s) => FilterStreamBuilder::new_from_deflated(&s.color_channel)
                    .finish(&serialize_settings),
                Repr::Jpeg(j) => FilterStreamBuilder::new_from_jpeg_data(j.data.as_ref())
                    .finish(&serialize_settings),
                Repr::Png(p) => FilterStreamBuilder::new_from_png_idat(
                    &p.data,
                    Predictor {
                        colors: p.colors,
                        bits_per_component: p.bits_per_component.as_u8(),
                        columns: p.columns,
                    },
                )
                .finish(&serialize_settings),
                Repr::PngAlpha(p) => FilterStreamBuilder::new_from_png_idat(
                    &p.color,
                    Predictor { colors: p.colors, bits_per_component: 8, columns: p.columns },
                )
                .finish(&serialize_settings),
            };

            let mut image_x_object = chunk.image_xobject(root_ref, filter_stream.encoded_data());
            filter_stream.write_filters(image_x_object.deref_mut().deref_mut());
            image_x_object.width(self.size().0 as i32);
            image_x_object.height(self.size().1 as i32);

            if let Repr::Png(PngRepr { palette: Some(palette), .. }) = repr {
                // Indexed (palette) image: the samples are indices into the
                // PNG's `PLTE` table, which becomes the color lookup.
                let hival = (palette.len() / 3).saturating_sub(1) as i32;
                image_x_object
                    .color_space()
                    .indexed(Name(b"DeviceRGB"), hival, palette);
            } else if let Some(icc_ref) = icc_ref {
                image_x_object.pair(Name(b"ColorSpace"), icc_ref);
            } else {
                set_colorspace(cs, image_x_object.deref_mut());
            }

            if self.0.interpolate {
                image_x_object.interpolate(true);
            }

            // Photoshop CMYK images need to be inverted, see
            // https://github.com/sile-typesetter/libtexpdf/blob/1891bee5e0b73165e4a259f910d3ea3fe1df0b42/jpegimage.c#L25-L51
            // I'm not sure if this applies to all JPEG CMYK images out there, but for now we just
            // always do it. In libtexpdf, they only seem to do it if they can find the Adobe APP
            // marker.
            if let Repr::Jpeg(j) = repr {
                if j.invert_cmyk {
                    image_x_object
                        .decode([1.0, 0.0].repeat(self.color_space().num_components() as usize));
                }
            }

            image_x_object.bits_per_component(repr.bits_per_component().as_u8() as i32);
            if let Some(soft_mask_id) = alpha_mask {
                image_x_object.s_mask(soft_mask_id);
            }
            image_x_object.finish();

            Ok(chunk)
        });

        chunk_container.streams.images.push(chunk);
    }
}

const PNG_TRANSFORMATIONS: Transformations = Transformations::EXPAND;

fn png_metadata(data: &[u8]) -> Result<ImageMetadata, String> {
    let cursor = Cursor::new(data);
    let mut decoder = png::Decoder::new(cursor);
    decoder.set_transformations(PNG_TRANSFORMATIONS);
    let reader = decoder
        .read_info()
        .map_err(|e| e.to_string().to_ascii_lowercase())?;
    let info = reader.info();

    let size = (info.width, info.height);
    let (color_type, bit_depth) = reader.output_color_type();
    let bits_per_component = match bit_depth {
        // We will normalize to 8 when decoding.
        BitDepth::One | BitDepth::Two | BitDepth::Four | BitDepth::Eight => BitsPerComponent::Eight,
        BitDepth::Sixteen => BitsPerComponent::Sixteen,
    };

    let (image_color_space, has_alpha) = match color_type {
        ColorType::Grayscale => (ImageColorspace::Luma, false),
        ColorType::GrayscaleAlpha => (ImageColorspace::Luma, true),
        ColorType::Rgb => (ImageColorspace::Rgb, false),
        ColorType::Rgba => (ImageColorspace::Rgb, true),
        ColorType::Indexed => {
            return Err("image uses an indexed color space, which is unsupported".to_string())
        }
    };
    let icc = info
        .icc_profile
        .as_ref()
        .and_then(|i| get_icc_profile_type(i, image_color_space));

    Ok(ImageMetadata {
        has_alpha,
        size,
        bits_per_component,
        color_space: image_color_space,
        icc,
    })
}

fn decode_png(data: &[u8]) -> Result<Repr, String> {
    let cursor = Cursor::new(data);
    let mut decoder = png::Decoder::new(cursor);
    decoder.set_transformations(PNG_TRANSFORMATIONS);
    let mut reader = decoder
        .read_info()
        .map_err(|e| e.to_string().to_ascii_lowercase())?;
    let mut img_data = vec![0; reader.output_buffer_size().ok_or("image is too large")?];
    let _ = reader
        .next_frame(&mut img_data)
        .map_err(|e| e.to_string())?;
    let (color_type, bit_depth) = reader.output_color_type();

    let color_space = match color_type {
        ColorType::Rgb => ColorSpace::RGB,
        ColorType::Rgba => ColorSpace::RGBA,
        ColorType::Grayscale => ColorSpace::Luma,
        ColorType::GrayscaleAlpha => ColorSpace::LumaA,
        _ => unreachable!(),
    };

    let (color_channel, alpha_channel, bits_per_component) = match bit_depth {
        BitDepth::Eight => handle_u8_image(&img_data, color_space),
        BitDepth::Sixteen => handle_u16_image(&img_data, color_space),
        _ => return Err("image has an unsupported bit-depth".to_string()),
    };

    Ok(Repr::Sampled(SampledRepr {
        color_channel,
        alpha_channel,
        bits_per_component,
    }))
}

/// Choose how to embed a PNG and produce its (deferred) representation:
/// passthrough when the bytes can be reused verbatim, an alpha de-interleave for
/// 8-bit alpha PNGs, and a full decode for everything else. `no_icc` gates
/// palette passthrough, whose `/Indexed` color space can't carry an ICC profile.
fn png_inner(data: Data, no_icc: bool) -> Deferred<Result<Repr, String>> {
    match png_passthrough(data.as_ref()).filter(|repr| repr.palette.is_none() || no_icc) {
        Some(repr) => Deferred::new(move || Ok(Repr::Png(repr))),
        None if png_alpha_eligible(data.as_ref()) => {
            Deferred::new(move || png_deinterleave_alpha(data.as_ref()))
        }
        None => Deferred::new(move || decode_png(data.as_ref())),
    }
}

/// If `data` is a PNG that can be embedded losslessly via `FlateDecode` plus a
/// PNG predictor, return its passthrough representation.
///
/// A PNG's IDAT is already a zlib stream of PNG-filtered scanlines, which is
/// exactly what a PDF `/FlateDecode` filter with `/Predictor 15` consumes — so
/// for eligible images we can hand the data to the reader verbatim, skipping the
/// decode and re-encode entirely.
///
/// Eligible PNGs are non-interlaced and opaque (no alpha channel and no `tRNS`
/// chunk), and one of:
/// - grayscale at a bit depth of 1, 2, 4, or 8 (a `DeviceGray` image),
/// - truecolor (RGB) at a bit depth of 8 (a `DeviceRGB` image),
/// - palette/indexed at a bit depth of 1, 2, 4, or 8 (an `/Indexed` image whose
///   `PLTE` table becomes the color lookup).
///
/// Everything else — alpha (handled via a separate, de-interleaved soft mask),
/// interlacing (Adam7 reorders the scanlines), and 16-bit (Typst's decode path
/// downsamples to 8-bit anyway) — returns `None` and is decoded as usual. The
/// eligibility conditions guarantee no `EXPAND` transformation changes the
/// pixels, so the [`ImageMetadata`] computed by [`png_metadata`] still matches.
fn png_passthrough(data: &[u8]) -> Option<PngRepr> {
    let chunks = parse_png_chunks(data)?;
    if chunks.interlace != 0 || chunks.idat.is_empty() || chunks.width == 0 || chunks.has_trns {
        return None;
    }

    // Map the color type to a component count and color space, allowing only the
    // bit depths PNG defines for that type (minus 16-bit, which we decode).
    let (colors, palette) = match chunks.color_type {
        // Grayscale: 1, 2, 4, 8 bit.
        0 if chunks.bit_depth <= 8 => (1, None),
        // Truecolor (RGB): only 8 bit. 16-bit deflates poorly (high-entropy low
        // bytes), so passing it through bloats the PDF ~10x for no speedup —
        // decoding (which downsamples to 8-bit) is both smaller and faster.
        2 if chunks.bit_depth == 8 => (3, None),
        // Palette: 1, 2, 4, 8 bit. A `PLTE` chunk is mandatory; its length must
        // be a whole number of RGB triples.
        3 if chunks.bit_depth <= 8 => {
            let palette = chunks.plte.filter(|p| !p.is_empty() && p.len() % 3 == 0)?;
            (1, Some(palette))
        }
        // grayscale + alpha (4), RGBA (6), or any 16-bit / odd combination.
        _ => return None,
    };

    let bits_per_component = match chunks.bit_depth {
        1 => BitsPerComponent::One,
        2 => BitsPerComponent::Two,
        4 => BitsPerComponent::Four,
        8 => BitsPerComponent::Eight,
        _ => return None,
    };

    Some(PngRepr {
        data: chunks.idat,
        colors,
        columns: chunks.width,
        bits_per_component,
        palette,
    })
}

/// Whether `data` is an alpha PNG that [`png_deinterleave_alpha`] can split
/// without a full decode: 8-bit grayscale+alpha or RGBA, non-interlaced. A cheap
/// header peek — the heavy inflate/de-interleave happens later, off-thread.
fn png_alpha_eligible(data: &[u8]) -> bool {
    // IHDR is always the first chunk and its body starts 16 bytes in, so the bit
    // depth is at byte 24, color type at 25, and interlace method at 28.
    data.get(..8) == Some(b"\x89PNG\r\n\x1a\n".as_slice())
        && matches!(data.get(25), Some(4 | 6))
        && data.get(24) == Some(&8)
        && data.get(28) == Some(&0)
}

/// Embed an alpha PNG by splitting it into a color image plus a soft mask
/// *without un-filtering the pixels*.
///
/// PNG filters are per-channel — every predictor references the same channel a
/// fixed number of bytes back — so once the IDAT is inflated we can de-interleave
/// the still-filtered scanlines into a color stream and an alpha stream, each a
/// valid PNG-predictor stream in its own right. PDF's `/Predictor 15` then does
/// the un-filtering on the reader's side (`Colors = 3`/`1` for the color image,
/// `Colors = 1` for the mask). The original per-scanline filters are preserved,
/// so the re-deflated streams compress as well as the source PNG.
///
/// Only the (mandatory) inflate and re-deflate remain; un-filtering and
/// pixel-buffer assembly are skipped. Falls back to a full decode for anything
/// that isn't a plain 8-bit alpha PNG.
fn png_deinterleave_alpha(data: &[u8]) -> Result<Repr, String> {
    let Some(chunks) = parse_png_chunks(data) else {
        return decode_png(data);
    };
    let color_channels: usize = match chunks.color_type {
        4 => 1, // grayscale + alpha
        6 => 3, // RGBA
        _ => return decode_png(data),
    };
    if chunks.bit_depth != 8 || chunks.interlace != 0 || chunks.width == 0 || chunks.idat.is_empty()
    {
        return decode_png(data);
    }

    let width = chunks.width as usize;
    let height = chunks.height as usize;
    let channels = color_channels + 1;
    let stride = 1 + width * channels;

    let raw = inflate(&chunks.idat)?;
    if raw.len() < stride.saturating_mul(height) {
        // Truncated or unexpected layout; let the full decoder report the error.
        return decode_png(data);
    }

    let mut color = Vec::with_capacity(height * (1 + width * color_channels));
    let mut alpha = Vec::with_capacity(height * (1 + width));
    for row in raw.chunks_exact(stride).take(height) {
        // Each scanline starts with its filter byte, which applies to every
        // channel; copy it to both split streams.
        color.push(row[0]);
        alpha.push(row[0]);
        for pixel in row[1..].chunks_exact(channels) {
            color.extend_from_slice(&pixel[..color_channels]);
            alpha.push(pixel[color_channels]);
        }
    }

    Ok(Repr::PngAlpha(PngAlphaRepr {
        color: deflate_encode(&color),
        alpha: deflate_encode(&alpha),
        colors: color_channels as u8,
        columns: chunks.width,
    }))
}

/// The `IHDR`/`IDAT`/`PLTE`/`tRNS` contents needed to decide how to embed a PNG.
struct PngChunks {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
    /// The concatenated, still-compressed `IDAT` (a zlib stream).
    idat: Vec<u8>,
    plte: Option<Vec<u8>>,
    has_trns: bool,
}

/// Parse a PNG's chunks far enough to choose an embedding strategy. Returns
/// `None` if the data isn't a PNG or is truncated.
fn parse_png_chunks(data: &[u8]) -> Option<PngChunks> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    if data.get(..8)? != SIGNATURE {
        return None;
    }

    // width, height, bit_depth, color_type, interlace_method.
    let mut ihdr: Option<(u32, u32, u8, u8, u8)> = None;
    let mut idat = Vec::new();
    let mut plte = None;
    let mut has_trns = false;
    let mut pos = 8;

    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes(data.get(pos..pos + 4)?.try_into().ok()?) as usize;
        let kind = data.get(pos + 4..pos + 8)?;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(len)?;
        // Each chunk's data is followed by a 4-byte CRC.
        if body_end.checked_add(4)? > data.len() {
            return None;
        }
        let body = &data[body_start..body_end];

        match kind {
            b"IHDR" => {
                let width = u32::from_be_bytes(body.get(0..4)?.try_into().ok()?);
                let height = u32::from_be_bytes(body.get(4..8)?.try_into().ok()?);
                ihdr = Some((width, height, *body.get(8)?, *body.get(9)?, *body.get(12)?));
            }
            b"PLTE" => plte = Some(body.to_vec()),
            b"tRNS" => has_trns = true,
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }

        pos = body_end + 4;
    }

    let (width, height, bit_depth, color_type, interlace) = ihdr?;
    Some(PngChunks { width, height, bit_depth, color_type, interlace, idat, plte, has_trns })
}

/// Inflate a zlib stream (a PNG `IDAT`).
fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(data)
        .read_to_end(&mut out)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

fn jpeg_metadata(data: &[u8]) -> Result<ImageMetadata, String> {
    let reader = Cursor::new(data);
    let mut decoder = JpegDecoder::new(reader);
    decoder
        .decode_headers()
        .map_err(|e| e.to_string().to_ascii_lowercase())?;

    let size = {
        let dimensions = decoder
            .dimensions()
            .ok_or("failed to read image dimensions".to_string())?;
        (dimensions.0 as u32, dimensions.1 as u32)
    };

    let image_color_space = decoder
        .input_colorspace()
        .and_then(|c| c.try_into().ok())
        .ok_or("failed to read image colorspace".to_string())?;

    let icc = decoder
        .icc_profile()
        .and_then(|d| get_icc_profile_type(&d, image_color_space));

    Ok(ImageMetadata {
        has_alpha: false,
        size,
        bits_per_component: BitsPerComponent::Eight,
        color_space: image_color_space,
        icc,
    })
}

fn decode_jpeg(data: Data) -> Result<Repr, String> {
    let reader = Cursor::new(data.as_ref());
    let mut decoder = JpegDecoder::new(reader);
    decoder
        .decode_headers()
        .map_err(|e| e.to_string().to_ascii_lowercase())?;

    let input_color_space = decoder
        .input_colorspace()
        .ok_or("failed to read image colorspace".to_string())?;

    if matches!(
        input_color_space,
        ColorSpace::Luma
            | ColorSpace::YCbCr
            | ColorSpace::RGB
            | ColorSpace::CMYK
            | ColorSpace::YCCK
    ) {
        Ok(Repr::Jpeg(JpegRepr {
            data,
            bits_per_component: BitsPerComponent::Eight,
            invert_cmyk: matches!(input_color_space, ColorSpace::YCCK | ColorSpace::CMYK),
        }))
    } else {
        // JPEGs shouldn't be able to have a different color space?
        Err("image has an unknown color space".to_string())
    }
}

fn decode_gif(data: Data) -> Result<Repr, String> {
    let mut decoder = gif::DecodeOptions::new();
    decoder.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = decoder
        .read_info(data.as_ref())
        .map_err(|e| e.to_string().to_ascii_lowercase())?;
    let first_frame = decoder
        .read_next_frame()
        .map_err(|e| e.to_string())?
        .ok_or("GIF image seems to be empty".to_string())?;

    let (color_channel, alpha_channel, bits_per_component) =
        handle_u8_image(first_frame.buffer.as_ref(), ColorSpace::RGBA);

    Ok(Repr::Sampled(SampledRepr {
        color_channel,
        alpha_channel,
        bits_per_component,
    }))
}

fn gif_metadata(data: &[u8]) -> Result<ImageMetadata, String> {
    let size = imagesize::blob_size(data).map_err(|e| e.to_string().to_ascii_lowercase())?;

    Ok(ImageMetadata {
        // We always decode GIFs using RGBA, see `decode_gif`
        has_alpha: true,
        bits_per_component: BitsPerComponent::Eight,
        size: (size.width as u32, size.height as u32),
        color_space: ImageColorspace::Rgb,
        icc: None,
    })
}

fn webp_metadata(data: &[u8]) -> Result<ImageMetadata, String> {
    let mut decoder = image_webp::WebPDecoder::new(std::io::Cursor::new(data))
        .map_err(|e| e.to_string().to_ascii_lowercase())?;
    let size = decoder.dimensions();
    let color_space = ImageColorspace::Rgb;
    let icc = decoder
        .icc_profile()
        .map_err(|e| e.to_string().to_ascii_lowercase())?
        .and_then(|d| get_icc_profile_type(&d, color_space));

    Ok(ImageMetadata {
        has_alpha: decoder.has_alpha(),
        bits_per_component: BitsPerComponent::Eight,
        size,
        color_space,
        icc,
    })
}

fn decode_webp(data: Data) -> Result<Repr, String> {
    let mut decoder = image_webp::WebPDecoder::new(std::io::Cursor::new(data.as_ref()))
        .map_err(|e| e.to_string().to_ascii_lowercase())?;
    let mut first_frame = vec![0; decoder.output_buffer_size().ok_or("image is too large")?];
    decoder
        .read_image(&mut first_frame)
        .map_err(|e| e.to_string().to_ascii_lowercase())?;

    let color_space = if decoder.has_alpha() {
        ColorSpace::RGBA
    } else {
        ColorSpace::RGB
    };

    let (color_channel, alpha_channel, bits_per_component) =
        handle_u8_image(&first_frame, color_space);

    Ok(Repr::Sampled(SampledRepr {
        color_channel,
        alpha_channel,
        bits_per_component,
    }))
}

fn handle_u8_image(data: &[u8], cs: ColorSpace) -> (Vec<u8>, Option<Vec<u8>>, BitsPerComponent) {
    let mut alphas = if cs.has_alpha() {
        Vec::with_capacity(data.len() / cs.num_components())
    } else {
        Vec::new()
    };

    let color_channel = match cs {
        ColorSpace::RGB => deflate_encode(data),
        ColorSpace::RGBA => {
            let mut buf = Vec::with_capacity(data.len() * 3 / 4);
            data.chunks_exact(4).for_each(|data| {
                buf.extend_from_slice(&data[0..3]);
                alphas.push(data[3]);
            });
            deflate_encode(&buf)
        }
        ColorSpace::Luma => deflate_encode(data),
        ColorSpace::LumaA => {
            let mut buf = Vec::with_capacity(data.len() / 2);
            data.chunks_exact(2).for_each(|data| {
                buf.push(data[0]);
                alphas.push(data[1]);
            });
            deflate_encode(&buf)
        }
        // PNG/WEBP/GIF only support those three, so should be enough?
        _ => unimplemented!(),
    };

    let alpha_channel = if !alphas.is_empty() && alphas.iter().any(|v| *v != 255) {
        Some(deflate_encode(&alphas))
    } else {
        None
    };

    (color_channel, alpha_channel, BitsPerComponent::Eight)
}

fn handle_u16_image(data: &[u8], cs: ColorSpace) -> (Vec<u8>, Option<Vec<u8>>, BitsPerComponent) {
    let mut alphas = if cs.has_alpha() {
        Vec::with_capacity(data.len() / cs.num_components())
    } else {
        Vec::new()
    };

    let encoded_image = match cs {
        ColorSpace::RGB => deflate_encode(data),
        ColorSpace::RGBA => {
            let mut buf = Vec::with_capacity(data.len() * 3 / 4);
            data.chunks_exact(8).for_each(|data| {
                buf.extend_from_slice(&data[0..6]);
                alphas.extend_from_slice(&data[6..]);
            });
            deflate_encode(&buf)
        }
        ColorSpace::Luma => deflate_encode(data),
        ColorSpace::LumaA => {
            let mut buf = Vec::with_capacity(data.len() / 2);
            data.chunks_exact(4).for_each(|data| {
                buf.extend_from_slice(&data[0..2]);
                alphas.extend_from_slice(&data[2..]);
            });
            deflate_encode(&buf)
        }
        // PNG/WEBP/GIF only support those three, so should be enough?
        _ => unimplemented!(),
    };

    let encoded_mask = if !alphas.is_empty() {
        Some(deflate_encode(&alphas))
    } else {
        None
    };

    (encoded_image, encoded_mask, BitsPerComponent::Sixteen)
}

fn get_icc_profile_type(data: &[u8], color_space: ImageColorspace) -> Option<GenericICCProfile> {
    let wrapper = match color_space {
        ImageColorspace::Rgb => GenericICCProfile::Rgb(ICCProfile::new(data)?),
        ImageColorspace::Luma => GenericICCProfile::Luma(ICCProfile::new(data)?),
        ImageColorspace::Cmyk => GenericICCProfile::Cmyk(ICCProfile::new(data)?),
    };

    Some(wrapper)
}

#[cfg(test)]
mod tests {
    use crate::image::Image;
    use std::sync::Arc;

    #[test]
    fn invalid_png_image() {
        let e = Image::from_png(Arc::new(b"dfngiudfg".to_vec()).into(), false);
        assert!(e.is_err());
    }

    #[test]
    fn invalid_jpeg_image() {
        let e = Image::from_jpeg(Arc::new(b"dfngiudfg".to_vec()).into(), false);
        assert!(e.is_err());
    }
}
