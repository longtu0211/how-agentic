# 【读】文件地图（retrieval.py）：第 4 章的“可替换排序器”层 —— search_knowledge 内部换 BM25 / 向量 / 融合 / 重排，但工具协议不变
# 【读】入口：make_ranker(settings) 返回一个 rank(candidates, query) 函数；config.retrieval.mode 选模式
# 【读】四种模式：lexical → 返回 None（用 knowledge.rank_lexical）；dense → 只用向量相似度；hybrid → BM25 与向量 RRF 融合；rerank → 融合后再用 CrossEncoder 重排
"""直接调用 Sentence Transformers，将返回的名次对应到原始片段。"""
from functools import lru_cache
from pathlib import Path

from fusion import fuse
from knowledge import rank_lexical

# 【读】默认模型与固定 revision（钉住版本，避免上游仓库悄悄更新导致实验不可复现）
# 【读】QUERY_PREFIX 是 bge 中文模型的推荐检索指令前缀：查询要加前缀，文档不加
EMBEDDING = ("BAAI/bge-small-zh-v1.5", "7999e1d3359715c523056ef9478215996d62a620")
RERANKER = ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825")
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


# 【读】check_length()：用 tokenizer 统计长度，超过模型上限就报错 —— 长片段/长问题要在检索前拦截
# 【Py】tokenizer(texts, text_pair=pairs) 是 HuggingFace 的标准调用方式（单句或句对）
def check_length(tokenizer, texts, limit, pairs=None):
    lengths = tokenizer(texts, text_pair=pairs, truncation=False, return_length=True)["length"]
    if max(lengths, default=0) > limit:
        raise ValueError(f"片段或查询超过模型的 {limit} token 上限，请减小切分长度")


# 【读】make_ranker()：工厂函数 —— 根据 config 的 retrieval.mode 构造对应的排序函数（lexical 返回 None）
def make_ranker(settings):
    mode = settings.get("mode", "lexical")
    # 【读】lexical：直接返回 None，让 search() 用默认的 BM25（不加载任何模型，零依赖）
    if mode == "lexical":
        return None
    # 【读】先校验 mode 与候选窗口 window；只有进入非 lexical 才延迟 import sentence_transformers（不跑语义检索时就不需要装大依赖）
    window = settings.get("window", 10)
    if mode not in {"dense", "hybrid", "rerank"} or not 1 <= window <= 100:
        raise ValueError("检索模式或候选窗口无效")
    from sentence_transformers import SentenceTransformer, CrossEncoder, util

    # 【读】加载句向量模型 SentenceTransformer（CPU 上跑）；embedding_path 可指向本地目录（离线实验用）
    # 【读】默认 BAAI/bge-small-zh-v1.5：把文本编码成归一化向量；trust_remote_code=False 禁止执行远程代码
    source = settings.get("embedding_path") or EMBEDDING[0]
    local = bool(settings.get("embedding_path"))
    if local and not (Path(source) / "modules.json").is_file():
        raise ValueError("嵌入模型目录须包含 modules.json 与池化配置，请下载完整模型仓库")
    encoder = SentenceTransformer(source, device="cpu", trust_remote_code=False,
                                  local_files_only=local, revision=None if local else EMBEDDING[1])
    # 【读】rerank 模式才加载 CrossEncoder 重排模型（mmarco-mMiniLMv2，多语言）；max_length=512 限制输入长度
    cross = None
    if mode == "rerank":
        local_cross = bool(settings.get("reranker_path"))
        cross = CrossEncoder(settings.get("reranker_path") or RERANKER[0], device="cpu",
                             trust_remote_code=False, local_files_only=local_cross,
                             revision=None if local_cross else RERANKER[1], max_length=512)

    # 【读】@lru_cache(maxsize=1)：只缓存最近一份候选集的向量（缓存键是 texts 元组，内容变了自动重算）
    # 【Py】lru_cache 缓存函数返回值；同一份资料目录不会被重复编码
    @lru_cache(maxsize=1)
    def embeddings(texts):
        # 只缓存最近一份正文；内容变化后由缓存键触发重新编码。
        # 【读】normalize_embeddings=True：向量归一化后点积 = 余弦相似度
        check_length(encoder.tokenizer, list(texts), encoder.max_seq_length)
        return encoder.encode(list(texts), normalize_embeddings=True, convert_to_tensor=True,
                              batch_size=8, show_progress_bar=False)

    # 【读】rank()：实际排序函数 —— 输入候选片段与查询，输出带分数字段的候选列表
    # 【读】核心逻辑：查询加 QUERY_PREFIX → 编码 → 与候选向量算语义相似度 → 按模式决定直接返回 / 融合 / 重排
    def rank(candidates, query):
        if not candidates:
            return []
        # 【读】取出候选文本，给查询拼前缀；semantic_search 返回每个候选的 corpus_id（下标）与分数
        texts = tuple(item["text"] for item in candidates)
        question = QUERY_PREFIX + query
        check_length(encoder.tokenizer, [question], encoder.max_seq_length)
        vector = encoder.encode([question], normalize_embeddings=True, convert_to_tensor=True,
                                show_progress_bar=False)
        hits = util.semantic_search(vector, embeddings(texts), top_k=len(candidates))[0]
        # 【读】把分数写进 dense_score 字段，并保留原始片段字段（name/version/start/end 等）
        dense = [{**candidates[hit["corpus_id"]], "dense_score": float(hit["score"])} for hit in hits]
        # 【读】dense 模式到此为止：直接按向量相似度排序返回
        if mode == "dense":
            return dense
        # 【读】hybrid：把 BM25 与 dense 各自的 top window 候选交给 fuse()（RRF 融合），保留融合后的 pool
        pool = fuse([rank_lexical(candidates, query)[:window], dense[:window]], limit=2 * window)
        if mode == "hybrid":
            return pool
        # 【读】rerank：用 CrossEncoder 对融合后的候选逐对 (查询, 文档) 打分，输出带 rerank_score 的最终列表
        # 【读】batch_size=2 小批次降低 CPU 内存峰值；documents 是候选正文列表
        documents = [item["text"] for item in pool]
        check_length(cross.tokenizer, [query] * len(pool), 512, documents)
        # 小批次降低 CPU 内存峰值，仍用同一个模型逐对评分。
        results = cross.rank(query, documents, batch_size=2, show_progress_bar=False)
        return [{**pool[item["corpus_id"]], "rerank_score": float(item["score"])} for item in results]

    return rank
