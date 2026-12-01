# Precision

[← Cost and diagrams](cost-and-diagrams.md) · [Contents](README.md)

## Precision constants

`expex.eps`, `expex.tiny` and `expex.huge` are the limits of whatever floating dtype
they meet, so the same code is right in bfloat16, float32 and float64:

```python
@expex.fn
def entropy_safe[N](p: f32[N]) -> f32:
    return -(p * jnp.log(p + expex.tiny)).sum()       # tiny of p's dtype

x = jnp.ones(3, jnp.bfloat16)
x + expex.eps                                         # bfloat16's epsilon: 0.0078125
x / (x.sum() + 1e3 * expex.eps)                       # scaled, still in x's dtype
jnp.maximum(x, expex.tiny(x))                         # as an argument: give it the array
```
