"""EWQ scoring for SAM3 ONNX modules, ported from PhD-Project/ewq.ipynb.

The commented-out variants in the notebook are selected with mode:
	layer        layer scores only
	block        block scores only
	block_layer  normalise both, then add
"""
import json
import os

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

try:
	from .compare import _getIdx
except ImportError:
	from compare import _getIdx


### Dynamic quantization supports these weighted operators in the sweep.
WEIGHT_INPUTS = {"Conv": (1,), "MatMul": (1,)}
MIN_BLOCK_COVERAGE = 0.5


def _weight_entropy(weight_matrix, epsilon=0.01):
	w_flat = weight_matrix.view(-1).float()
	size_w = w_flat.numel()
	p = F.softmax(w_flat, dim=0)
	entropy = -torch.sum(p * torch.log(p + epsilon)).item()
	return entropy, size_w


def _block_ewq_score(weight_list, epsilon=0.01, score_op="*"):
	### "*": size-weighted mean (paper eq. 3.2). "/": existing YOLO behaviour.
	total_weighted = 0.0
	total_params = 0

	for W in weight_list:
		if isinstance(W, torch.nn.Parameter):
			W = W.data
		h_wi, size_wi = _weight_entropy(W, epsilon)
		total_weighted += h_wi * size_wi if score_op == "*" else h_wi / size_wi
		total_params += size_wi

	if total_params > 0:
		return total_weighted / total_params
	return 0.0


def _normalize_scores(scores):
	arr = np.array(scores, dtype=np.float64)
	min_val = arr.min()
	max_val = arr.max()
	normalized = (arr - min_val) / (max_val + 1e-8)
	return normalized.tolist()


def _normalize_dict(scores):
	min_val = min(scores.values())
	max_val = max(scores.values())

	return {
		k: (v - min_val) / (max_val + 1e-8)
		for k, v in scores.items()
	}


def _rank_layers(scores, tiebreak=None):
	### Lowest score first. Ties keep tiebreak order, then graph order, so runs repeat exactly.
	arr = np.array(scores)
	indices = np.arange(len(arr))
	if tiebreak is None:
		return np.lexsort((indices, arr)).tolist()
	return np.lexsort((indices, np.array(tiebreak), arr)).tolist()


class ewq():
	def __init__(self, model_dir, modules, mode="layer", score_op="*", block_regex=None):
		if mode not in ("layer", "block", "block_layer"):
			raise ValueError(f"Unknown mode: {mode}")
		if score_op not in ("*", "/"):
			raise ValueError(f"Unknown score_op: {score_op}")
		if mode != "layer" and not block_regex:
			raise ValueError(f"mode={mode} needs block_regex")
		self.model_dir = model_dir
		self.modules = modules
		self.mode = mode
		self.score_op = score_op
		self.block_regex = block_regex
		self.layer_names = []    # module::node
		self.weight_keys = []    # (module, initializer), per node
		self.weight_params = []  # size per node; 0 for further users of a shared weight
		self.weights = {}        # (module, initializer) -> tensor
		self.all_params = 0

	def filter(self):
		self._loadWeights()
		if not self.layer_names:
			raise RuntimeError(f"No quantizable weights found in {self.modules}")

		layer_scores = self._layerScores() if self.mode != "block" else None
		block_scores = self._blockScores() if self.mode != "layer" else None
		raw_scores = self._combineScores(layer_scores, block_scores)
		raw_scores = _normalize_scores(raw_scores)
		self._saveScores(raw_scores)

		blocks = [_getIdx(name, self.block_regex) for name in self.layer_names]
		order = {block: i for i, block in enumerate(dict.fromkeys(blocks))}
		ranked = _rank_layers(raw_scores, [order[block] for block in blocks])

		arr = [[self.layer_names[i], self.weight_params[i]] for i in ranked]
		total_param = sum(self.weight_params)
		print(f"[ewq:{self.mode}] {len(arr)} nodes, {total_param} params, "
			f"{total_param / self.all_params:.1%} of all model params")
		return arr, total_param

	def _loadWeights(self):
		self.layer_names, self.weight_keys, self.weight_params = [], [], []
		self.weights, self.all_params = {}, 0

		for module in self.modules:
			model = onnx.load(os.path.join(self.model_dir, f"{module}.onnx"))
			inits = {init.name: init for init in model.graph.initializer}
			self.all_params += sum(int(np.prod(init.dims)) for init in model.graph.initializer)

			for node in model.graph.node:
				for position in WEIGHT_INPUTS.get(node.op_type, ()):
					if position >= len(node.input) or node.input[position] not in inits:
						continue
					init = inits[node.input[position]]
					if len(init.dims) < 2:
						continue
					key = (module, init.name)
					is_new = key not in self.weights
					if is_new:
						W_np = numpy_helper.to_array(init)
						self.weights[key] = torch.from_numpy(np.array(W_np, dtype=np.float32))
					self.layer_names.append(f"{module}::{node.name}")
					self.weight_keys.append(key)
					self.weight_params.append(self.weights[key].numel() if is_new else 0)
					break
			del model, inits

		if len(set(self.layer_names)) != len(self.layer_names):
			raise ValueError("Node names must be unique within a module to select them for quantization")

	def _layerScores(self):
		return [_block_ewq_score([self.weights[key]], score_op=self.score_op) for key in self.weight_keys]

	def _blockScores(self):
		### Each node gets its block's score. Shared weights count once per block.
		blocks = [_getIdx(name, self.block_regex) for name in self.layer_names]

		matched = sum(w for name, block, w in zip(self.layer_names, blocks, self.weight_params) if block != name)
		total = sum(self.weight_params)
		if matched < MIN_BLOCK_COVERAGE * total:
			sample = "\n  ".join(self.layer_names[:10])
			raise ValueError(
				f"block_regex {self.block_regex!r} matches only {matched / total:.1%} of params. "
				f"Names may be anonymised, or the pattern needs changing. Example names:\n  {sample}")
		print(f"[ewq:{self.mode}] block_regex covers {matched / total:.1%} of params; "
			f"the rest are single-node blocks")

		block_weights = {}
		for block, key in zip(blocks, self.weight_keys):
			block_weights.setdefault(block, {})[key] = self.weights[key]
		scores = {block: _block_ewq_score(list(weights.values()), score_op=self.score_op)
			for block, weights in block_weights.items()}
		return {name: scores[block] for name, block in zip(self.layer_names, blocks)}

	def _combineScores(self, layer_scores, block_scores):
		if self.mode == "layer":
			return layer_scores
		if self.mode == "block":
			return [block_scores[name] for name in self.layer_names]

		### block + layer: normalise before adding
		layer_scores = _normalize_scores(layer_scores)
		block_scores = _normalize_dict(block_scores)
		return [score + block_scores[name] for name, score in zip(self.layer_names, layer_scores)]

	def _saveScores(self, scores):
		os.makedirs("results", exist_ok=True)
		out_file = os.path.join("results", f"sam3_ewq_{self.mode}.json")
		with open(out_file, "w") as f:
			json.dump({"score_op": self.score_op, "scores": scores, "layer_names": self.layer_names}, f, indent=2)
