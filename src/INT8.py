"""Dynamic quantization and COCO evaluation for SAM3 ONNX modules."""
import json
import os
import shutil
from pathlib import Path

import onnx
import yaml

VISION = "sam3_vision_encoder"
TEXT = "sam3_text_encoder"
DECODER = "sam3_decoder_text"
REQUIRED_MODULES = (VISION, TEXT, DECODER)  # what SAM3ONNXInference needs to run


def addPerformance(boxmap50, boxmap, segmap50, segmap, size, name,
		nodes_to_quantize=None, arr_name=None, targetRatio=None, actualRatio=None, **extra):
	path = "performance.json"

	config = {
		"model_name": name,
		"arr_name": arr_name,
		"targetRatio": targetRatio,
		"actualRatio": actualRatio,
		"model_size_mb": float(size),
		"box_map50": float(boxmap50),
		"box_map50_95": float(boxmap),
		"seg_map50": float(segmap50),
		"seg_map50_95": float(segmap),
		"nodes_to_quantize": nodes_to_quantize,
		**extra,
	}

	# load existing records (if any), append, and write back
	records = []
	if os.path.exists(path) and os.path.getsize(path) > 0:
		with open(path, "r", encoding="utf-8") as f:
			records = json.load(f)
	records.append(config)

	### Replace in one step, so a crash can't lose earlier results in a long sweep.
	with open(path + ".tmp", "w", encoding="utf-8") as f:
		json.dump(records, f, indent=4)
	os.replace(path + ".tmp", path)

	return config


def _coco_paths(data):
	### Same yaml format as coco_paths in api_for_usage.py
	path = Path(data).resolve()
	spec = yaml.safe_load(path.read_text(encoding="utf-8"))
	root = (path.parent / spec.get("path", ".")).resolve()
	return root / spec["annotations"], root / spec["val"]


def _moduleFiles(model_dir, module):
	### The .onnx file plus the external data files it points to.
	path = Path(model_dir) / f"{module}.onnx"
	model = onnx.load(str(path), load_external_data=False)
	locations = set()
	for init in model.graph.initializer:
		for entry in init.external_data:
			if entry.key == "location":
				locations.add(entry.value)
	return [path] + [Path(model_dir) / location for location in sorted(locations)]


class DynamicQuantizer:
	def __init__(self, model_dir, data, nodes_quantize, suffix, modules,
			print_original=False, print_quantized=False, run_info=None, **eval_options):
		self.model_dir = model_dir
		self.data = data
		self.nodes_quantize = nodes_quantize
		self.suffix = suffix
		self.modules = modules
		self.print_original = print_original
		self.print_quantized = print_quantized
		self.run_info = run_info or {}
		self.eval_options = eval_options

	def dynamic_quantize(self):
		if self.print_original:
			metrics = self._val(self.model_dir, os.path.join("outputs", "sam3_float"))
			size_mb = self._modelSize(self.model_dir)
			addPerformance(*metrics, size_mb, "sam3_float", eval_settings=self.run_info.get("eval_settings"))
			print(">>> VAL BEFORE", *metrics, "MODEL_SIZE", size_mb, "<<<")

		name = f"DYNAMIC_sam3_{self.suffix}"
		quantized_dir = os.path.join("q_models", name)
		os.makedirs(quantized_dir, exist_ok=True)

		per_module = self._splitNodes()
		for module in dict.fromkeys((*self.modules, *REQUIRED_MODULES)):
			self._quantizeModule(module, per_module.get(module, []), quantized_dir)

		if not self.print_quantized:
			return quantized_dir

		metrics = self._val(quantized_dir, os.path.join("outputs", name))
		size_mb = self._modelSize(quantized_dir)
		addPerformance(*metrics, size_mb, name, nodes_to_quantize=self.nodes_quantize, **self.run_info)
		print(">>> VAL AFTER", *metrics, "MODEL_SIZE", size_mb, "MODEL_NAME", quantized_dir, "<<<")
		return (*metrics, quantized_dir)

	def _splitNodes(self):
		per_module = {}
		for full_name in self.nodes_quantize:
			module, node = full_name.split("::", 1)
			per_module.setdefault(module, []).append(node)
		return per_module

	def _quantizeModule(self, module, nodes, quantized_dir):
		output = Path(quantized_dir) / f"{module}.onnx"

		if not nodes:
			for source in _moduleFiles(self.model_dir, module):
				target = Path(quantized_dir) / source.relative_to(self.model_dir)
				target.parent.mkdir(parents=True, exist_ok=True)
				target.unlink(missing_ok=True)
				try:
					os.link(source, target)
				except OSError:
					shutil.copy2(source, target)
			return

		try:
			from .quantize import SUPPORTED_DYNAMIC_OP_TYPES, partial_quantize_onnx
		except ImportError:
			from quantize import SUPPORTED_DYNAMIC_OP_TYPES, partial_quantize_onnx

		partial_quantize_onnx(
			Path(self.model_dir) / f"{module}.onnx",
			output,
			nodes_to_quantize=nodes,
			op_types_to_quantize=SUPPORTED_DYNAMIC_OP_TYPES,
		)

	def _modelSize(self, model_dir):
		### Only the modules that run, including external data. Other modules in the folder don't count.
		total = 0
		for module in dict.fromkeys((*self.modules, *REQUIRED_MODULES)):
			total += sum(os.path.getsize(path) for path in _moduleFiles(model_dir, module))
		return total / (1024 * 1024)

	def _val(self, model_dir, output_dir):
		try:
			from .evaluate import evaluate_coco
		except ImportError:
			from evaluate import evaluate_coco

		annotations, image_dir = _coco_paths(self.data)
		metrics = evaluate_coco(model_dir, annotations, image_dir, output_dir, **self.eval_options)
		return (metrics["coco_eval_bbox_AP_50"], metrics["coco_eval_bbox_AP"],
			metrics["coco_eval_segm_AP_50"], metrics["coco_eval_segm_AP"])
