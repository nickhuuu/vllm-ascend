# softmax_batch_invariant

## Description

- **Function**: Batch-invariant softmax along a selected dimension, registered on NPU for both `aten::softmax` and `aten::_softmax` when Triton is available.
- **Formula**: For a row with maximum $m$, return $p_i = \exp(x_i-m) / \sum_j \exp(x_j-m)$.
- **Algorithm flow**: Resolve the requested dtype, subtract the maximum, exponentiate, sum and divide. For FP16 exponentials the sum and division use FP32, and the probabilities are cast back to FP16. The input is not modified.
- **Supported modes**: Uses the existing batch-invariance registration. The single-card regression suite targets Atlas A2 and A3.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `input_` | Input | Logits | FP16, BF16, FP32 | ND |
| `dim` | Attribute | Reduction dimension; negative dimensions accepted | int | scalar |
| `dtype` | Attribute | Optional output dtype, or the `half_to_float` switch for `aten::_softmax` | torch.dtype, bool or None | scalar |
| result | Output | Probabilities, same shape and device as input | Requested dtype, otherwise input dtype | ND |

## Constraints

An FP16 denominator cannot represent 65,536 even when all logits are finite
and each exponential equals one. Passing an explicit dtype to `torch.sum`
would bypass the last-axis batch-invariant reduction in `vllm_ascend/batch_invariant.py`.
Instead, only the FP16 branch converts the reduction input to FP32. This adds
a temporary FP32 input and does not change the graph-mode registration.

## Origin and Differences

- **Origin**: Adapted from vLLM's batch-invariant softmax.
- **Differences**: The NPU implementation serves two ATen signatures using existing tensor operations. No new kernel, warmup registration, or configuration switch is required.

## Test Cases

The precision tests compare against CPU FP32 softmax. Flat 65,536- and
131,072-token rows use exact probabilities and check normalization, since
an absolute tolerance alone could accept all zeros.

```bash
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_batch_invariant_ops.py -k softmax_batch_invariant
```
