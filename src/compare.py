"""Ratio -> nodes selection, ported from PhD-Project/compare.ipynb (ratio mode)."""
import json
import re
from collections import Counter, defaultdict
from itertools import groupby, product


### 第一步：判断是否连续
def _getIdx(node_name, block_regex):
	### eg. 'sam3_vision_encoder::/trunk/blocks.3/attn/MatMul' -> 'sam3_vision_encoder::/trunk/blocks.3'
	### A node that matches nothing is its own block.
	m = re.search(block_regex, node_name) if block_regex else None
	return node_name[:m.end()] if m else node_name


def _checkContinuous(arr, block_regex):
	### arr: [(node_name, weight_size), ...]
	continuousArr = []

	# 第一步：统计每个idx出现次数。
	count = Counter(_getIdx(node_name, block_regex) for node_name, _ in arr)

	# 第二步：若idx出现次数大于1，且连续出现，则作为数组加入continuousArr。
	for idx, group in groupby(arr, key=lambda x: _getIdx(x[0], block_regex)):
		group = list(group)
		if count[idx] > 1 and len(group) == count[idx]:
			continuousArr.append(group)
		else:
			continuousArr.extend(group)

	# 第三步：返回continuousArr
	return continuousArr


### 第二步：计算百分比
def _reshape(obj):
	### [(x1, y1), (x2, y2), ...] -> [ [x1, x2, ...], y1+y2+... ]
	if isinstance(obj, list):
		x, y = [], 0
		for i in obj:
			x.append(i[0])
			y += i[1]
	else:
		x, y = obj[0], obj[1]

	return [x, y]


def getClosestNodes(arr, target, block_regex):
	arr = [tuple(p) for p in arr]
	continuousArr = _checkContinuous(arr, block_regex)
	reshapedArr = [_reshape(i) for i in continuousArr]

	closestNodes, closestParam = [], 0

	for nodes, param in reshapedArr:
		### param == 0: a further user of a shared weight, already counted.
		if param == 0 or abs(target - closestParam - param) < abs(target - closestParam):
			closestParam += param
			closestNodes.append(nodes)
		else:
			break

	closestNodes = [y for x in closestNodes for y in (x if isinstance(x, list) else [x])]
	return closestNodes


### 第三步：组装
def calTargetParam(targetRatio, totalParam):
	return targetRatio * totalParam


def addConfig(targetRatio, targetParam, actualRatio, actualParam, got, arr_name):
	config = {
		'arr_name': arr_name,
		'targetRatio': targetRatio,
		'targetParam': targetParam,
		'actualRatio': actualRatio,
		'actualParam': actualParam,
		'got': got,
	}
	return config


def addQuantizedNodes(arr, arrName, NODES, totalParam, targetRatio, block_regex):
	### add and config
	targetParam = calTargetParam(targetRatio, totalParam)
	got = getClosestNodes(arr, targetParam, block_regex)

	gotSet = set(got)
	actualParam = sum(w for name, w in arr if name in gotSet)
	actualRatio = actualParam / totalParam

	### Nothing fits this target. Never pass an empty list on: ORT reads it as "quantize everything".
	if got:
		NODES[tuple(got)].append((actualRatio, arrName, targetRatio))

	config = addConfig(
		targetRatio=targetRatio,
		targetParam=targetParam,
		actualParam=actualParam,
		actualRatio=actualRatio,
		got=got,
		arr_name=arrName,
	)
	return config, actualRatio


def getQuantizedNodes(arrs, total_param, block_regex, step=10, ratios=None, config_path='configs.json'):
	### the first item in arrs is the baseline: it sets the ratios the others are compared at.
	NODES = defaultdict(list)

	configs = []
	baselineRatios = []

	first, *rest = arrs.items()
	name, arr = first

	targets = ratios if ratios else [i / step for i in range(1, step)]
	for targetRatio in targets:
		config, baselineRatio = addQuantizedNodes(arr, name, NODES, total_param, targetRatio, block_regex)
		configs.append(config)
		if baselineRatio > 0 and baselineRatio not in baselineRatios:
			baselineRatios.append(baselineRatio)

	for (name, arr), baselineRatio in product(rest, baselineRatios):
		config, _ = addQuantizedNodes(arr, name, NODES, total_param, baselineRatio, block_regex)
		configs.append(config)

	with open(config_path, 'w') as f:
		json.dump({
			'baselineRatios': baselineRatios,
			'NODES': list(NODES.values()),
			'configs': configs,
		}, f, indent=4)

	return NODES
