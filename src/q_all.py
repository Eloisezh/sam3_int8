"""EWQ -> quantize -> evaluate -> plot for every ratio, ported from PhD-Project/q_all.py.

python -m src.q_all --config configs/run.yaml
python -m src.q_all --config configs/run.yaml --list-nodes
python -m src.q_all --config configs/run.yaml --modes block --ratios 0.1 --max-images 1
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

try:
	from .compare import _getIdx, getQuantizedNodes
	from .ewq import ewq
	from .INT8 import DynamicQuantizer
	from .plot_json import extractList, plot
except ImportError:
	from compare import _getIdx, getQuantizedNodes
	from ewq import ewq
	from INT8 import DynamicQuantizer
	from plot_json import extractList, plot

PERFORMANCE = "performance.json"
CONFIGS = "configs.json"


def load_config(config_path):
	path = Path(config_path)
	if not path.exists():
		raise FileNotFoundError(f"Config file not found: {config_path}")
	cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
	if not cfg:
		raise ValueError(f"Config file is empty: {config_path}")
	return cfg


def _loadPerformance(performance_json):
	if not os.path.exists(performance_json) or os.path.getsize(performance_json) == 0:
		return []
	with open(performance_json, "r", encoding="utf-8") as f:
		return json.load(f)


def _isDone(nodes, performance_json):
	### nodes=None is the float baseline.
	return any(record["nodes_to_quantize"] == nodes for record in _loadPerformance(performance_json))


def _checkSettings(settings, performance_json):
	### Results from different settings must not end up on one plot.
	for record in _loadPerformance(performance_json):
		if record.get("eval_settings") != settings:
			raise ValueError(
				f"{performance_json} has results from other settings: "
				f"{record.get('eval_settings')} vs {settings}. Move it away to start a new sweep.")


def _suffix(arr_name, target):
	### Baseline targets are 0.10, 0.20, ...; other variants use the ratio the baseline reached.
	text = f"{target:.2f}" if round(target, 2) == target else f"{target:.4f}"
	return f"{arr_name}_t{text}"


def parse_args(argv=None):
	parser = argparse.ArgumentParser(description="EWQ quantization sweep for SAM3")
	parser.add_argument("--config", "-c", required=True)
	parser.add_argument("--modes", nargs="+", default=None, help="Overrides modes in the config")
	parser.add_argument("--ratios", nargs="+", type=float, default=None, help="Default: all of 0.1-0.9")
	parser.add_argument("--max-images", type=int, default=None, help="Overrides max_images in the config")
	parser.add_argument("--list-nodes", action="store_true", help="Print selectable nodes and their blocks, then stop")
	parser.add_argument("--delete-models", action="store_true",
		help="Delete each quantized model once its results are in performance.json")
	return parser.parse_args(argv)


def main(argv=None):
	args = parse_args(argv)
	cfg = load_config(args.config)

	modes = args.modes or cfg.get("modes", ["block", "layer", "block_layer"])
	modes = sorted(modes, key=lambda mode: mode != "block")  # block is the baseline when present
	block_regex = cfg.get("block_regex")
	modules = cfg["modules"]
	eval_options = {
		"device": cfg.get("device", "auto"),
		"score_threshold": cfg.get("score_threshold", 0.25),
		"mask_threshold": cfg.get("mask_threshold", 0.5),
		"max_images": args.max_images if args.max_images is not None else cfg.get("max_images"),
	}
	settings = {key: eval_options[key] for key in ("score_threshold", "mask_threshold", "max_images")}
	settings["quantization_method"] = "dynamic_conv_matmul_quint8"

	if args.list_nodes:
		arr, total_param = ewq(cfg["model_dir"], modules, "layer", cfg.get("score_op", "*"), block_regex).filter()
		for name, size in sorted(arr):
			print(f"{size:>12} {_getIdx(name, block_regex):<60} {name}")
		return 0

	_checkSettings(settings, PERFORMANCE)

	### 第一步：EWQ
	arrs = {}
	total_param = None
	for mode in modes:
		arrs[f"arr_{mode}"], total_param = ewq(
			cfg["model_dir"], modules, mode, cfg.get("score_op", "*"), block_regex).filter()

	### 第二步：获取量化节点
	NODES = getQuantizedNodes(arrs, total_param, block_regex, step=cfg.get("step", 10),
		ratios=args.ratios, config_path=CONFIGS)
	print(f"{len(NODES)} distinct node sets to quantize")

	### 第三步：量化 + 评估
	results = []
	for index, (nodes, cfgs) in enumerate(NODES.items(), start=1):
		nodes_list = list(nodes)
		actualRatio, arr_name, targetRatio = cfgs[0]
		suffix = _suffix(arr_name, targetRatio)
		if _isDone(nodes_list, PERFORMANCE):
			print(f"[{index}/{len(NODES)}] {suffix}: already done")
			continue

		print(f"[{index}/{len(NODES)}] {suffix}: {len(nodes_list)} nodes, actual ratio {actualRatio:.4f}")
		try:
			quantizer = DynamicQuantizer(
				cfg["model_dir"], cfg["data"], nodes_list, suffix, modules,
				print_original=not _isDone(None, PERFORMANCE), print_quantized=True,
				run_info={"arr_name": arr_name, "targetRatio": targetRatio, "actualRatio": actualRatio,
					"eval_settings": settings},
				**eval_options)
			quantizer.dynamic_quantize()
			results.append((suffix, "success"))
		except Exception as error:
			print(f"[error] {suffix}: {error}", file=sys.stderr)
			results.append((suffix, f"failed: {error}"))
		finally:
			if args.delete_models:
				shutil.rmtree(os.path.join("q_models", f"DYNAMIC_sam3_{suffix}"), ignore_errors=True)

	### 第四步：分析结果（绘图）
	names = (None, *modes)
	if _loadPerformance(PERFORMANCE):
		os.makedirs("results", exist_ok=True)
		extracted = extractList(CONFIGS, PERFORMANCE, names)
		plot(extracted, x_label="model_size_mb", metrics=["box_map50", "box_map50_95", "seg_map50", "seg_map50_95"],
			arrs=names, save_path=os.path.join("results", "ewq_sweep.png"))

	print("\nSummary:")
	for suffix, status in results:
		print(f"  - {suffix}: {status}")
	return 1 if any(status != "success" for _, status in results) else 0


if __name__ == "__main__":
	raise SystemExit(main())
