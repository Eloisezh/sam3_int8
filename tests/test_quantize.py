import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
import pytest

from src.quantize import partial_quantize_onnx


@pytest.mark.parametrize(
    ("op_type", "input_shape", "output_shape", "weight"),
    [
        ("MatMul", [1, 2], [1, 2], np.eye(2, dtype=np.float32)),
        ("Conv", [1, 1, 2, 2], [1, 1, 2, 2], np.ones((1, 1, 1, 1), dtype=np.float32)),
    ],
)
def test_partial_quantize_records_runtime_version_for_dynamic_ops(
    tmp_path, op_type, input_shape, output_shape, weight
):
    model_input = tmp_path / f"{op_type}.onnx"
    model_output = tmp_path / f"{op_type}_quantized.onnx"
    graph = helper.make_graph(
        [helper.make_node(op_type, ["x", "weights"], ["y"], name="target")],
        op_type,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
        [numpy_helper.from_array(weight, "weights")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, model_input)

    manifest = partial_quantize_onnx(
        model_input,
        model_output,
        nodes_to_quantize=["target"],
        op_types_to_quantize=[op_type],
    )

    assert manifest["onnxruntime_version"] == ort.__version__
    assert manifest["op_types_to_quantize"] == [op_type]
    assert manifest["integer_op_counts"][{"Conv": "ConvInteger", "MatMul": "MatMulInteger"}[op_type]] == 1
    assert model_output.is_file()
    assert model_output.with_suffix(".quantization.json").is_file()
    quantized = onnx.load(model_output, load_external_data=False)
    assert any(node.name == "target_quant" for node in quantized.graph.node)
    assert any(initializer.data_type == TensorProto.UINT8 for initializer in quantized.graph.initializer)


def test_partial_quantize_rejects_unsupported_dynamic_operator(tmp_path):
    model_input = tmp_path / "input.onnx"
    model_input.touch()
    with pytest.raises(ValueError, match="Unsupported dynamic operator types"):
        partial_quantize_onnx(model_input, tmp_path / "out.onnx", op_types_to_quantize=["Gemm"])
