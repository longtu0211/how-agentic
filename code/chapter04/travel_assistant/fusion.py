# 【读】文件地图（fusion.py）：RRF（Reciprocal Rank Fusion）—— 把 BM25 和向量两路排名合并成一个排名
# 【读】规则：每条候选的融合分 = 各路排名中 1/(k+名次) 之和；不比较不同排序器的原始分数（量纲不同没法比）
"""按来源身份合并不同检索路径的候选。"""
# 【读】fuse(rankings, k=60, limit=3)：rankings 是若干路排序结果（列表的列表）
def fuse(rankings, k=60, limit=3):
    scores, items = {}, {}
    for ranking in rankings:
        seen = set()
        for rank, item in enumerate(ranking, start=1):
            # 【读】去重键 = (name, version, start, end)：同一个片段要能在不同排序器之间被认出是“同一条”
            # 【读】每个排序器内部先去重（同一片段在单路结果里只计一次），再按名次累加 1/(k+rank)
            key = (item["name"], item["version"], item["start"], item["end"])
            if key in seen:
                continue
            seen.add(key)
            items[key] = item
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    # 【读】按融合分降序取前 limit 条，附带 fusion_score 字段
    keys = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [{**items[key], "fusion_score": scores[key]} for key in keys]
