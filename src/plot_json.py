"""Metrics vs model size, ported from PhD-Project/plot_json.ipynb."""
import json
import math
import re

from matplotlib import pyplot as plt


### 第一步：Json转列表
def parseName(name):
	m = re.search(r'arr_(\w+)', name)
	return (m.group(1)) if m else None


def extractList(config_json, performance_json, arrs):
	### arrs: [None, "block", "layer", "block_layer"]
	### extracted: {"block": {"model_size_mb": [...], "box_map50": [...]}, ...}
	extracted = {}

	attributes = ["model_size_mb", "box_map50", "box_map50_95", "seg_map50", "seg_map50_95"]
	for arr in arrs:
		extracted[arr] = {k: [] for k in attributes}

	with open(config_json, 'r') as f:
		configs = json.load(f)["configs"]

	with open(performance_json, 'r') as f:
		performances = json.load(f)

	### original performance
	for performance in performances:
		if not parseName(performance["model_name"]):
			for k in attributes:
				extracted[None][k].append(performance[k])

	### q performance
	for config in configs:
		name = parseName(config["arr_name"])
		for performance in performances:
			if config["got"] == performance["nodes_to_quantize"]:
				for k in attributes:
					extracted[name][k].append(performance[k])
				break

	return extracted


### 第二步：绘图
def plot(extracted, x_label, metrics, arrs, save_path=None):
	ncols = 2
	nrows = math.ceil(len(metrics) / ncols)
	fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)

	for ax, metric in zip(axes.flat, metrics):
		for arr in arrs:
			if arr:
				pairs = sorted(zip(extracted[arr][x_label], extracted[arr][metric]))
				ax.plot([p[0] for p in pairs], [p[1] for p in pairs], marker="o", label=arr)
		if None in extracted and extracted[None][metric]:
			ax.axhline(extracted[None][metric][0], ls="--", c="gray", label="original")
		ax.set_title(metric)
		ax.set_xlabel(x_label)
		ax.set_ylabel(metric)
		ax.invert_xaxis()
		ax.legend()

	for ax in axes.flat[len(metrics):]:
		ax.axis("off")

	fig.tight_layout()
	if save_path:
		fig.savefig(save_path, dpi=150)
	else:
		plt.show()
	plt.close(fig)
