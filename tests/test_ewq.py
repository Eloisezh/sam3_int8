"""Pipeline tests on a tiny synthetic SAM3: same module names, inputs and outputs, no real weights."""
import json
import os
import sys
import types

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto as T, helper as h, numpy_helper
from PIL import Image

from src import q_all
from src.compare import _checkContinuous, getClosestNodes, getQuantizedNodes
from src.ewq import _block_ewq_score, _rank_layers, ewq
from src.plot_json import extractList

REGEX = r"(?:blocks|layers)\.\d+"
OPSET = 17
Q, MASK = 3, 64


def _weight(name, shape, seed, scale=0.05):
	values = np.random.default_rng(seed).normal(0, scale, shape).astype(np.float32)
	return numpy_helper.from_array(values, name)


def _save(path, nodes, inputs, outputs, inits, external=False):
	graph = h.make_graph(nodes, "g", inputs, outputs, inits)
	model = h.make_model(graph, opset_imports=[h.make_opsetid("", OPSET)])
	model.ir_version = 8
	if external:
		onnx.save(model, path, save_as_external_data=True, all_tensors_to_one_file=True,
			location=os.path.basename(path) + ".data", size_threshold=0)
	else:
		onnx.save(model, path)


def build_vision(path):
	nodes = [
		h.make_node("Conv", ["images", "w0"], ["x0"], "/trunk/blocks.0/conv/Conv", kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
		h.make_node("Conv", ["x0", "w1"], ["x1"], "/trunk/blocks.0/conv2/Conv", kernel_shape=[1, 1]),
		h.make_node("Conv", ["x1", "w2"], ["x2"], "/trunk/blocks.1/conv/Conv", kernel_shape=[1, 1]),
		h.make_node("Conv", ["x2", "w3"], ["x3"], "/neck/Conv", kernel_shape=[1, 1]),
	] + [h.make_node("Identity", ["x3"], [out], f"/id{i}") for i, out in
		enumerate(["fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2"])]
	inits = [_weight("w0", (8, 3, 3, 3), 0), _weight("w1", (16, 8, 1, 1), 1),
		_weight("w2", (16, 16, 1, 1), 2), _weight("w3", (4, 16, 1, 1), 3)]
	_save(path, nodes, [h.make_tensor_value_info("images", T.FLOAT, [1, 3, 16, 16])],
		[h.make_tensor_value_info(n, T.FLOAT, [1, 4, 16, 16])
			for n in ["fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2"]],
		inits, external=True)


def build_text(path):
	nodes = [
		h.make_node("Cast", ["tokens"], ["f"], "/cast", to=T.FLOAT),
		h.make_node("MatMul", ["f", "w_text"], ["m"], "/text/resblocks.0/mlp/MatMul"),
		h.make_node("Reshape", ["m", "shape"], ["text_features"], "/reshape"),
		h.make_node("Greater", ["tokens", "minus1"], ["text_mask"], "/mask"),
	]
	inits = [_weight("w_text", (32, 32), 4), numpy_helper.from_array(np.array([32, 1, 1], np.int64), "shape"),
		numpy_helper.from_array(np.array(-1, np.int64), "minus1")]
	_save(path, nodes, [h.make_tensor_value_info("tokens", T.INT64, [1, 32])],
		[h.make_tensor_value_info("text_features", T.FLOAT, [32, 1, 1]),
		h.make_tensor_value_info("text_mask", T.BOOL, [1, 32])], inits)


def build_decoder(path):
	def head(index, size, shape, out):
		nodes = [h.make_node("MatMul", ["pool", f"w_dec{index}"], [f"o{index}"], f"/dec/layers.{index}/MatMul"),
			h.make_node("Reshape", [f"o{index}", f"s{index}"], [out], f"/dec/reshape{index}")]
		inits = [_weight(f"w_dec{index}", (2, size), 10 + index),
			numpy_helper.from_array(np.array(shape, np.int64), f"s{index}")]
		return nodes, inits

	nodes = [
		h.make_node("ReduceMean", ["fpn_feat_2"], ["a"], "/mean_a", keepdims=0),
		h.make_node("ReduceMean", ["prompt_features"], ["b"], "/mean_b", keepdims=0),
		h.make_node("Reshape", ["a", "pair"], ["a2"], "/ra"),
		h.make_node("Reshape", ["b", "pair"], ["b2"], "/rb"),
		h.make_node("Concat", ["a2", "b2"], ["pool"], "/concat", axis=1),
	]
	inits = [numpy_helper.from_array(np.array([1, 1], np.int64), "pair")]
	for index, (size, shape, out) in enumerate([
			(Q, [1, Q, 1], "pred_logits"), (1, [1, 1], "presence_logit_dec"),
			(Q * 4, [1, Q, 4], "pred_boxes"), (Q * MASK * MASK, [1, Q, MASK, MASK], "pred_masks")]):
		n, i = head(index, size, shape, out)
		nodes += n
		inits += i
	inputs = [h.make_tensor_value_info(n, T.FLOAT, [1, 4, 16, 16]) for n in
		["fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2"]]
	inputs += [h.make_tensor_value_info("prompt_features", T.FLOAT, [32, 1, 1]),
		h.make_tensor_value_info("prompt_mask", T.BOOL, [1, 32])]
	output_shapes = [[1, Q, 1], [1, 1], [1, Q, 4], [1, Q, MASK, MASK]]
	outputs = [h.make_tensor_value_info(n, T.FLOAT, shape) for n, shape in
		zip(["pred_logits", "presence_logit_dec", "pred_boxes", "pred_masks"], output_shapes)]
	_save(path, nodes, inputs, outputs, inits)


@pytest.fixture
def fake_clip(monkeypatch):
	class Tokenizer:
		def __call__(self, texts, context_length):
			tokens = torch.zeros((len(texts), context_length), dtype=torch.long)
			tokens[:, :len(texts[0])] = torch.tensor([ord(c) % 50 for c in texts[0]])
			return tokens

	simple = types.SimpleNamespace(SimpleTokenizer=Tokenizer)
	monkeypatch.setitem(sys.modules, "clip", types.SimpleNamespace(simple_tokenizer=simple))


@pytest.fixture
def workspace(tmp_path, monkeypatch, fake_clip):
	monkeypatch.chdir(tmp_path)
	model_dir = tmp_path / "model"
	model_dir.mkdir()
	build_vision(str(model_dir / "sam3_vision_encoder.onnx"))
	build_text(str(model_dir / "sam3_text_encoder.onnx"))
	build_decoder(str(model_dir / "sam3_decoder_text.onnx"))
	(model_dir / "sam3_prompt_encoder.onnx").write_bytes(b"x" * 10_000_000)  # present but unused

	rng = np.random.default_rng(0)
	images = tmp_path / "images"
	images.mkdir()
	coco_images, annotations = [], []
	for i in range(3):
		name = f"{i}.jpg"
		Image.fromarray(rng.integers(0, 255, (24, 32, 3), np.uint8)).save(images / name)
		coco_images.append({"id": i + 1, "file_name": name, "height": 24, "width": 32})
		annotations.append({"id": i + 1, "image_id": i + 1, "category_id": 1, "bbox": [2, 2, 20, 16], "area": 320,
			"iscrowd": 0, "segmentation": [[2, 2, 22, 2, 22, 18, 2, 18]]})
	(tmp_path / "instances.json").write_text(json.dumps({"images": coco_images, "annotations": annotations,
		"categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]}))
	(tmp_path / "coco.yaml").write_text(f"path: {tmp_path}\nannotations: instances.json\nval: images\n")
	(tmp_path / "run.yaml").write_text(json.dumps({
		"model_dir": str(model_dir), "data": str(tmp_path / "coco.yaml"),
		"modules": ["sam3_vision_encoder", "sam3_text_encoder", "sam3_decoder_text"],
		"modes": ["block", "layer", "block_layer"], "block_regex": REGEX, "device": "cpu",
		"max_images": 3, "score_threshold": 0.0}))
	return tmp_path


### Scores
def test_score_op_star_is_size_weighted_mean():
	a, b = torch.rand(100), torch.rand(10000)
	ha = _block_ewq_score([a])
	hb = _block_ewq_score([b])
	assert _block_ewq_score([a, b]) == pytest.approx((100 * ha + 10000 * hb) / 10100)


def test_score_op_slash_ranks_largest_first_and_star_does_not():
	weights = [torch.normal(0, 0.05, (n,)) for n in (1000, 100000, 10000)]
	slash = [_block_ewq_score([w], score_op="/") for w in weights]
	star = [_block_ewq_score([w]) for w in weights]
	assert _rank_layers(slash) == [1, 2, 0]
	assert _rank_layers(star) != _rank_layers(slash)


def test_rank_ties_are_repeatable_and_keep_blocks_together():
	assert _rank_layers([1, 1, 0, 1]) == [2, 0, 1, 3]
	assert _rank_layers([0, 0, 0], tiebreak=[1, 0, 1]) == [1, 0, 2]


### Selection
ARR = [["m::/blocks.0/a", 10], ["m::/blocks.0/b", 10], ["m::/blocks.1/a", 40], ["m::/head", 40]]


def test_blocks_stay_whole():
	assert getClosestNodes(ARR, 12, REGEX) == ["m::/blocks.0/a", "m::/blocks.0/b"]
	groups = _checkContinuous([tuple(p) for p in ARR], REGEX)
	assert isinstance(groups[0], list) and len(groups) == 3


def test_all_nine_ratios_and_others_follow_baseline(tmp_path):
	path = tmp_path / "c.json"
	flipped = list(reversed(ARR))
	getQuantizedNodes({"arr_block": ARR, "arr_layer": flipped}, 100, REGEX, config_path=str(path))
	saved = json.loads(path.read_text())
	base = [c for c in saved["configs"] if c["arr_name"] == "arr_block"]
	assert [c["targetRatio"] for c in base] == pytest.approx([i / 10 for i in range(1, 10)])
	other = [c["targetRatio"] for c in saved["configs"] if c["arr_name"] == "arr_layer"]
	assert other == saved["baselineRatios"]


def test_empty_selection_never_reaches_nodes(tmp_path):
	arr = [["m::/big", 100], ["m::/small", 1]]
	nodes = getQuantizedNodes({"arr_layer": arr}, 101, None, ratios=[0.1], config_path=str(tmp_path / "c.json"))
	assert () not in nodes and len(nodes) == 0


### Weights
def test_finds_dynamic_ops_excludes_gemm_and_counts_shared_weights_once(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	path = tmp_path / "shared.onnx"
	nodes = [h.make_node("Conv", ["image", "conv_w"], ["conv_out"], "/conv"),
		h.make_node("MatMul", ["x", "w"], ["y"], "/blocks.0/first"),
		h.make_node("MatMul", ["y", "w"], ["z"], "/blocks.0/second"),
		h.make_node("MatMul", ["z", "z2"], ["out"], "/dynamic"),
		h.make_node("MatMul", ["w", "x"], ["left_constant"], "/constant_left"),
		h.make_node("Gemm", ["x", "gemm_w"], ["gemm_out"], "/gemm"),
		h.make_node("Add", ["x", "b"], ["z2"], "/add")]
	inits = [_weight("conv_w", (1, 1, 1, 1), 2), _weight("w", (4, 4), 0),
		_weight("gemm_w", (4, 4), 3), _weight("b", (4,), 1)]
	_save(str(path), nodes, [h.make_tensor_value_info("x", T.FLOAT, [4, 4]),
		h.make_tensor_value_info("image", T.FLOAT, [1, 1, 4, 4])],
		[h.make_tensor_value_info("out", T.FLOAT, None),
		h.make_tensor_value_info("conv_out", T.FLOAT, None)], inits)
	arr, total = ewq(str(tmp_path), ["shared"], "layer").filter()
	assert total == 17
	assert {name for name, _ in arr} == {
		"shared::/conv", "shared::/blocks.0/first", "shared::/blocks.0/second"
	}
	assert sum(weight_size for _, weight_size in arr) == total


def test_anonymised_names_stop_block_modes(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	path = tmp_path / "anon.onnx"
	_save(str(path), [h.make_node("MatMul", ["x", "w"], ["y"], "node_MatMul_1")],
		[h.make_tensor_value_info("x", T.FLOAT, [4, 4])], [h.make_tensor_value_info("y", T.FLOAT, None)],
		[_weight("w", (4, 4), 0)])
	with pytest.raises(ValueError, match="anonymised"):
		ewq(str(tmp_path), ["anon"], "block", block_regex=REGEX).filter()


### Full pipeline
def _ops(path):
	return [n.op_type for n in onnx.load(str(path), load_external_data=False).graph.node]


def test_full_sweep_resume_and_settings_guard(workspace, monkeypatch):
	assert q_all.main(["-c", "run.yaml"]) == 0

	records = json.loads((workspace / "performance.json").read_text())
	float_rec = records[0]
	assert float_rec["model_name"] == "sam3_float" and float_rec["nodes_to_quantize"] is None
	quant = records[1:]
	assert quant and all(r["model_name"].startswith("DYNAMIC_sam3_arr_") for r in quant)
	assert float_rec["model_size_mb"] < 1  # unused module's 10 MB file isn't counted
	full = [r for r in quant if r["actualRatio"] == 1.0]
	assert full

	for record in quant:
		name = record["model_name"]
		assert json.loads((workspace / "outputs" / name / "run.json").read_text())["status"] == "complete"
		selected = {}
		for full_name in record["nodes_to_quantize"]:
			module, node = full_name.split("::")
			selected.setdefault(module, []).append(node)
		for module in q_all.load_config("run.yaml")["modules"]:
			ops = _ops(workspace / "q_models" / name / f"{module}.onnx")
			has_integer_ops = "ConvInteger" in ops or "MatMulInteger" in ops
			assert has_integer_ops == (module in selected), (name, module)

	assert (workspace / "results" / "ewq_sweep.png").stat().st_size > 0
	extracted = extractList("configs.json", "performance.json", (None, "block", "layer", "block_layer"))
	assert extracted[None]["box_map50"] and all(extracted[m]["box_map50"] for m in ("block", "layer", "block_layer"))

	### Selected weights are represented by dynamic integer operators.
	last = workspace / "q_models" / full[0]["model_name"]
	decoder = onnx.load(str(last / "sam3_decoder_text.onnx"))
	assert any(node.op_type == "MatMulInteger" for node in decoder.graph.node)

	### Resume: nothing runs again
	class Fail:
		def __init__(self, *a, **k):
			raise AssertionError("should not run")
	monkeypatch.setattr(q_all, "DynamicQuantizer", Fail)
	assert q_all.main(["-c", "run.yaml"]) == 0
	assert len(json.loads((workspace / "performance.json").read_text())) == len(records)

	### Different settings: refuse to mix
	with pytest.raises(ValueError, match="other settings"):
		q_all.main(["-c", "run.yaml", "--max-images", "1"])


def test_failed_run_is_reported_not_fatal(workspace, monkeypatch):
	class Boom:
		def __init__(self, *a, **k):
			pass
		def dynamic_quantize(self):
			raise RuntimeError("boom")
	monkeypatch.setattr(q_all, "DynamicQuantizer", Boom)
	assert q_all.main(["-c", "run.yaml", "--modes", "layer", "--ratios", "0.5"]) == 1


def test_delete_models_after_results_are_recorded(workspace):
	args = ["-c", "run.yaml", "--modes", "layer", "--ratios", "0.5"]
	assert q_all.main([*args, "--delete-models"]) == 0
	records = json.loads((workspace / "performance.json").read_text())
	assert len(records) == 2 and all(r["model_size_mb"] > 0 for r in records)
	assert not list((workspace / "q_models").iterdir())
	for module in q_all.load_config("run.yaml")["modules"]:
		assert (workspace / q_all.load_config("run.yaml")["model_dir"] / f"{module}.onnx").is_file()

	### Off by default
	(workspace / "performance.json").unlink()
	assert q_all.main(args) == 0
	assert len(list((workspace / "q_models").iterdir())) == 1


def test_delete_models_removes_partial_model_after_failure(workspace, monkeypatch):
	class Partial:
		def __init__(self, model_dir, data, nodes, suffix, modules, **k):
			self.path = workspace / "q_models" / f"DYNAMIC_sam3_{suffix}"
		def dynamic_quantize(self):
			self.path.mkdir(parents=True)
			(self.path / "partial.onnx").touch()
			raise RuntimeError("boom")
	monkeypatch.setattr(q_all, "DynamicQuantizer", Partial)
	assert q_all.main(["-c", "run.yaml", "--modes", "layer", "--ratios", "0.5", "--delete-models"]) == 1
	assert not list((workspace / "q_models").iterdir())


def test_list_nodes_prints_blocks_and_stops(workspace, capsys):
	assert q_all.main(["-c", "run.yaml", "--list-nodes"]) == 0
	out = capsys.readouterr().out
	assert "sam3_vision_encoder::/trunk/blocks.0 " in out and "sam3_decoder_text::/dec/layers.3/MatMul" in out
	assert not (workspace / "performance.json").exists()
