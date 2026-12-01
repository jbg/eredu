//! Temporary matrix operands for the shared BF16 relative-attention contraction.
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, Dtype, Stream,
};
use std::{cell::RefCell, sync::OnceLock};

pub(super) fn eligible(keys: &Array, width: i32, rows: i32, visible: i32) -> bool {
    if width != 128 || rows < 512 || !(512..=4096).contains(&visible) {
        return false;
    }
    // Padded K and V use two BF16 elements per original cache coordinate.
    let bytes_per_bank = i64::from((keys.dim(2) + 31) / 32) * 32 * 128 * 4;
    i64::from(keys.dim(0)) * i64::from(keys.dim(1)) <= (32 * 1024 * 1024) / bytes_per_bank
}

pub(super) fn header() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        [
            super::super::arithmetic::metal_arithmetic_header(),
            include_str!("../matrix/fragment_layout.metal"),
            r#"inline ushort4 attention_bf16_four(device const bfloat16_t* p, size_t stride) {
            if (stride == 1) return ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
            return ushort4(as_type<ushort>(p[0]), as_type<ushort>(p[stride]),
                           as_type<ushort>(p[2*stride]), as_type<ushort>(p[3*stride]));
        }"#,
        ]
        .concat()
    })
}

pub(super) fn pack(keys: &Array, values: &Array, stream: &Stream) -> Result<Array, Exception> {
    let panels = (keys.dim(2) + 31) / 32;
    let banks = keys.dim(0) * keys.dim(1);
    let words = 32 * 128 / 2;
    let config = CustomKernelConfig::new()
        .with_grid([words, panels, banks])
        .with_thread_group([128, 1, 1])
        .with_output_arg([banks, panels, 2 * words], Dtype::Uint32);
    thread_local! {
        static PACK: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    PACK.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "bf16_attention_pairs",
                ["k", "v"],
                ["pairs"],
                include_str!("../bf16_attention_pairs.metal"),
                header(),
                false,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("attention operand packer initialized")
            .apply_one_device([keys, values], &config, stream)
    })
}
