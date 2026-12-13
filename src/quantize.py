import json
from pathlib import Path

import onnx

SUPPORTED_DYNAMIC_OP_TYPES = ("Conv", "MatMul")


def partial_quantize_onnx(
    model_input,
    model_output,
    *,
    nodes_to_quantize=None,
    nodes_to_exclude=None,
    op_types_to_quantize=("MatMul",),
):
    """Dynamically quantize constant Conv and/or MatMul weights in an ONNX model."""
    import onnxruntime
    from onnxruntime.quantization import quantize_dynamic, QuantType

    model_input = Path(model_input).resolve()
    model_output = Path(model_output).resolve()

    if not model_input.is_file():
        raise FileNotFoundError(model_input)
    if model_input == model_output:
        raise ValueError("model_output must be different from model_input")

    op_types = list(op_types_to_quantize)
    unsupported = set(op_types) - set(SUPPORTED_DYNAMIC_OP_TYPES)
    if unsupported:
        raise ValueError(f"Unsupported dynamic operator types: {sorted(unsupported)}")
    if not op_types:
        raise ValueError("op_types_to_quantize must not be empty")

    selected = None if nodes_to_quantize is None else list(nodes_to_quantize)
    if selected:
        source_model = onnx.load(str(model_input), load_external_data=False)
        node_types = {node.name: node.op_type for node in source_model.graph.node}
        missing = set(selected) - node_types.keys()
        if missing:
            raise ValueError(f"Selected nodes not found in model: {sorted(missing)}")
        unsupported_nodes = {
            name for name in selected if node_types[name] not in op_types
        }
        if unsupported_nodes:
            raise ValueError(f"Selected nodes have unsupported operator types: {sorted(unsupported_nodes)}")

    model_output.parent.mkdir(parents=True, exist_ok=True)

    # Both None and [] mean no node-name restriction in ORT.
    excluded = list(nodes_to_exclude or [])

    quantize_dynamic(
        model_input=str(model_input),
        model_output=str(model_output),
        op_types_to_quantize=op_types,
        nodes_to_quantize=selected,
        nodes_to_exclude=excluded,
        per_channel=False,
        reduce_range=False,
        weight_type=QuantType.QUInt8,
        use_external_data_format=True,
        extra_options={
            "MatMulConstBOnly": True,
        },
    )

    onnx.checker.check_model(str(model_output))
    quantized = onnx.load(str(model_output), load_external_data=False)
    integer_op_types = {"Conv": "ConvInteger", "MatMul": "MatMulInteger"}
    integer_op_counts = {
        integer_op_types[op_type]: sum(
            node.op_type == integer_op_types[op_type] for node in quantized.graph.node
        )
        for op_type in op_types
    }
    if not any(integer_op_counts.values()):
        raise RuntimeError("Quantization completed but produced no dynamic integer operators")
    if selected:
        converted_names = {
            node.name.removesuffix("_quant")
            for node in quantized.graph.node
            if node.op_type in integer_op_counts and node.name.endswith("_quant")
        }
        skipped = set(selected) - converted_names
        if skipped:
            raise RuntimeError(f"ONNX Runtime skipped selected nodes: {sorted(skipped)}")

    manifest = {
        "backend": "onnxruntime.quantize_dynamic",
        "onnxruntime_version": onnxruntime.__version__,
        "model_input": str(model_input),
        "model_output": str(model_output),
        "weight_type": "QUInt8",
        "op_types_to_quantize": op_types,
        "integer_op_counts": integer_op_counts,
        "matmul_integer_count": integer_op_counts.get("MatMulInteger", 0),
        "nodes_to_quantize": selected,
        "nodes_to_exclude": excluded,
    }
    manifest_path = model_output.with_suffix(".quantization.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Apply ONNX Runtime dynamic QUInt8 quantization to Conv/MatMul nodes."
    )
    parser.add_argument(
        "model_input",
        nargs="?",
        default="model/sam3_onnx/sam3_prompt_encoder.onnx",
    )
    parser.add_argument(
        "model_output",
        nargs="?",
        default="model/sam3_int8_onnx/sam3_prompt_encoder_int8.onnx",
    )
    parser.add_argument("--nodes-to-quantize", nargs="+")
    parser.add_argument("--nodes-to-exclude", nargs="*", default=[])
    parser.add_argument("--op-types", nargs="+", choices=SUPPORTED_DYNAMIC_OP_TYPES, default=["MatMul"])
    args = parser.parse_args()

    result = partial_quantize_onnx(
        args.model_input,
        args.model_output,
        nodes_to_quantize=args.nodes_to_quantize,
        nodes_to_exclude=args.nodes_to_exclude,
        op_types_to_quantize=args.op_types,
    )
    print(json.dumps(result, indent=2))
