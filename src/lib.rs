//! # burn-nope — No Positional Encoding for Burn
//!
//! Pure content-based attention without positional embeddings (Kimi K3).
//! Q·K^T attention without RoPE rotation — relies on causal masking
//! and content structure rather than explicit position encoding.
//!
//! Works best with recurrent architectures (KDA/GDN2) where temporal
//! order is captured through state updates rather than positional encoding.
use burn::tensor::{backend::Backend, Tensor};

/// Content-based scaled dot-product attention without position encoding.
///
/// `q, k, v`: `[B, T, NH, HD]`
/// `causal`: if true, mask future positions.
///
/// Returns `[B, T, NH, HD]` — attention output without RoPE rotation.
pub fn nope_attention<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    causal: bool,
) -> Tensor<B, 4> {
    let [_b, t, _nh, hd] = q.dims();
    let scale = (hd as f64).powf(-0.5);

    let scores = q
        .clone()
        .swap_dims(1, 2)
        .matmul(k.swap_dims(1, 2).swap_dims(2, 3))
        .mul_scalar(scale);

    let scores = if causal {
        let mask_vals: Vec<f32> = (0..t)
            .flat_map(|i| (0..t).map(move |j| if j > i { -1e9 } else { 0.0 }))
            .collect();
        let dev = scores.device();
        let mask = Tensor::<B, 1>::from_floats(mask_vals.as_slice(), &dev).reshape([1, 1, t, t]);
        scores.clone() + mask
    } else {
        scores
    };

    let scores = scores.clone() - scores.clone().max_dim(3);
    let attn = scores.exp();
    let attn = attn.clone() / attn.sum_dim(3);
    attn.matmul(v.swap_dims(1, 2)).swap_dims(1, 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;
    use burn_ndarray::{NdArray, NdArrayDevice};
    type B = NdArray;
    fn dev() -> NdArrayDevice {
        NdArrayDevice::default()
    }

    #[test]
    fn nope_shape_causal() {
        let q = Tensor::<B, 4>::random([1, 8, 2, 32], Distribution::Default, &dev());
        let k = Tensor::<B, 4>::random([1, 8, 2, 32], Distribution::Default, &dev());
        let v = Tensor::<B, 4>::random([1, 8, 2, 32], Distribution::Default, &dev());
        assert_eq!(nope_attention(q, k, v, true).dims(), [1, 8, 2, 32]);
    }
    #[test]
    fn nope_shape_non_causal() {
        let q = Tensor::<B, 4>::random([2, 4, 4, 16], Distribution::Default, &dev());
        let k = Tensor::<B, 4>::random([2, 4, 4, 16], Distribution::Default, &dev());
        let v = Tensor::<B, 4>::random([2, 4, 4, 16], Distribution::Default, &dev());
        assert_eq!(nope_attention(q, k, v, false).dims(), [2, 4, 4, 16]);
    }
}
