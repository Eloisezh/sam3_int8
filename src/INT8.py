"""Static INT8 quantization of SAM3 ONNX modules, ported from PhD-Project/INT8.py."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
import yaml
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image

VISION = "sam3_vision_encoder"
TEXT = "sam3_text_encoder"
DECODER = "sam3_decoder_text"
REQUIRED_MODULES = (VISION, TEXT, DECODER)  # what SAM3ONNXInference needs to run

CALIB_IMAGES = 11             # as in PhD-Project/INT8.py
DECODER_QUERIES_PER_IMAGE = 4
_DECODER_SAMPLES = {}         # (model_dir, calib_dir) -> samples, shared between runs


### Step 1. Prepare calibration data. One reader per module, because each ONNX file has its own inputs.
class ImageCalibrationDataReader(CalibrationDataReader):
	def __init__(self, image_paths, input_size):
		self.image_paths = image_paths
		self.input_size = input_size  # (height, width)
		self.idx = 0
		self.input_name = "images"

	def preprocess(self, frame):
		### Same as SAM3ONNXInference._image_features
		height, width = self.input_size
		with Image.open(frame) as source:
			resized = source.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
		image_data = ((np.asarray(resized, np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
		return np.ascontiguousarray(image_data)

	def get_next(self):
		if self.idx >= len(self.image_paths):
			return None
		batch = self.preprocess(self.image_paths[self.idx])
		self.idx += 1
		return {self.input_name: batch}


class TextCalibrationDataReader(CalibrationDataReader):
	def __init__(self, queries):
		import clip
		self.tokenizer = clip.simple_tokenizer.SimpleTokenizer()
		self.queries = queries
		self.idx = 0

	def get_next(self):
		if self.idx >= len(self.queries):
			return None
		tokens = self.tokenizer([self.queries[self.idx]], context_length=32).numpy().astype(np.int64)
		self.idx += 1
		return {"tokens": tokens}


class DecoderCalibrationDataReader(CalibrationDataReader):
	def __init__(self, samples):
		self.samples = samples
		self.idx = 0

	def get_next(self):
		if self.idx >= len(self.samples):
			return None
		sample = self.samples[self.idx]
		self.idx += 1
		return sample


### Step 2. Static quantize the model.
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


class StaticQuantizer():
	def __init__(self, model_dir, data, nodes_quantize, suffix, modules, calib_dir,
			print_original=False, print_quantized=False, run_info=None, **eval_options):
		self.model_dir = model_dir
		self.data = data
		self.nodes_quantize = nodes_quantize
		self.suffix = suffix
		self.modules = modules
		self.calib_dir = calib_dir
		self.print_original = print_original
		self.print_quantized = print_quantized
		self.run_info = run_info or {}
		self.eval_options = eval_options

	def static_quantize(self):
		if self.print_original:
			# before quant val
			metrics = self._val(self.model_dir, os.path.join("outputs", "sam3_float"))
			size_mb = self._modelSize(self.model_dir)
			addPerformance(*metrics, size_mb, "sam3_float", eval_settings=self.run_info.get("eval_settings"))
			print(">>> VAL BEFORE", *metrics, "MODEL_SIZE", size_mb, "<<<")

		# static quantize (main)
		name = f"QINT8_sam3_{self.suffix}"
		quantized_dir = os.path.join("q_models", name)
		os.makedirs(quantized_dir, exist_ok=True)

		per_module = self._splitNodes()
		for module in dict.fromkeys((*self.modules, *REQUIRED_MODULES)):
			nodes = per_module.get(module, [])
			reader = self._getReader(module) if nodes else None
			self._quantizeModule(module, nodes, reader, quantized_dir)

		# after quant val
		if not self.print_quantized:
			return quantized_dir

		metrics = self._val(quantized_dir, os.path.join("outputs", name))
		size_mb = self._modelSize(quantized_dir)
		addPerformance(*metrics, size_mb, name, nodes_to_quantize=self.nodes_quantize, **self.run_info)
		print(">>> VAL AFTER", *metrics, "MODEL_SIZE", size_mb, "MODEL_NAME", quantized_dir, "<<<")
		return (*metrics, quantized_dir)

	def _splitNodes(self):
		### module::node -> {module: [node, ...]}
		per_module = {}
		for full_name in self.nodes_quantize:
			module, node = full_name.split("::", 1)
			per_module.setdefault(module, []).append(node)
		return per_module

	def _getReader(self, module):
		if module == VISION:
			return ImageCalibrationDataReader(self._calibImages(), self._inputSize(module))
		if module == TEXT:
			return TextCalibrationDataReader(self._categoryNames())
		if module == DECODER:
			return DecoderCalibrationDataReader(self._captureDecoderInputs())
		raise NotImplementedError(f"No calibration reader for {module}: add one in _getReader")

	def _calibImages(self):
		paths = sorted(p for p in Path(self.calib_dir).iterdir()
			if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:CALIB_IMAGES]
		if not paths:
			raise FileNotFoundError(f"No calibration images in {self.calib_dir}")
		return paths

	def _inputSize(self, module):
		model = onnx.load(str(Path(self.model_dir) / f"{module}.onnx"), load_external_data=False)
		dims = model.graph.input[0].type.tensor_type.shape.dim
		return int(dims[2].dim_value), int(dims[3].dim_value)

	def _categoryNames(self):
		annotations, _ = _coco_paths(self.data)
		categories = json.loads(annotations.read_text(encoding="utf-8"))["categories"]
		return [row["name"] for row in sorted(categories, key=lambda row: row["id"])]

	def _captureDecoderInputs(self):
		### Decoder calibration inputs come from the float encoders.
		key = (str(self.model_dir), str(self.calib_dir))
		if key in _DECODER_SAMPLES:
			return _DECODER_SAMPLES[key]

		try:
			from .inference import SAM3ONNXInference
		except ImportError:
			from inference import SAM3ONNXInference

		queries = self._categoryNames()
		samples = []
		device = self.eval_options.get("device", "auto")
		with SAM3ONNXInference(self.model_dir, device=device) as engine:
			engine._cache_text(queries)
			for i, path in enumerate(self._calibImages()):
				with Image.open(path) as source:
					features, _ = engine._image_features(source.convert("RGB"))
				for j in range(DECODER_QUERIES_PER_IMAGE):
					query = queries[(i * DECODER_QUERIES_PER_IMAGE + j) % len(queries)]
					prompt, prompt_mask = engine.text_cache[query]
					samples.append({
						"fpn_feat_0": features["fpn_feat_0"], "fpn_feat_1": features["fpn_feat_1"],
						"fpn_feat_2": features["fpn_feat_2"], "fpn_pos_2": features["fpn_pos_2"],
						"prompt_features": prompt, "prompt_mask": prompt_mask})

		_DECODER_SAMPLES[key] = samples
		return samples

	def _quantizeModule(self, module, nodes, reader, quantized_dir):
		output = Path(quantized_dir) / f"{module}.onnx"

		### No selected nodes: reuse the float files. An empty list would make ORT quantize every node.
		if not nodes:
			for source in _moduleFiles(self.model_dir, module):
				target = Path(quantized_dir) / source.name
				target.unlink(missing_ok=True)
				try:
					os.link(source, target)
				except OSError:
					shutil.copy2(source, target)
			return

		quantize_static(
			str(Path(self.model_dir) / f"{module}.onnx"),
			str(output),
			calibration_data_reader=reader,
			weight_type=QuantType.QInt8,
			activation_type=QuantType.QUInt16,
			quant_format=QuantFormat.QDQ,
			nodes_to_quantize=nodes,
			per_channel=True,
			use_external_data_format=True,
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
