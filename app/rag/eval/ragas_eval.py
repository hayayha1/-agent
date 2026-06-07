"""闭环自动评测。

优先用 RAGAS（需安装 ragas + 配置评测 LLM）；不可用时降级为内置启发式评测，
输出 召回率 / 精准率 / 忠实度(Faithfulness) / 幻觉率 报表，离线即可运行。

运行：python -m app.rag.eval.ragas_eval
"""
from __future__ import annotations

from typing import Any

from app.rag.guardrails.faithfulness import faithfulness_score
from app.rag.schemas import EvalReport, RagQueryRequest
from app.utils.logging import get_logger

logger = get_logger(__name__)

# 评测数据集：{问题, 期望命中的关键词}
DEMO_DATASET: list[dict[str, Any]] = [
    {"question": "数字藏品的退款规则是什么", "keywords": ["退款", "售出"]},
    {"question": "如何完成实名认证", "keywords": ["实名", "身份证"]},
    {"question": "平台手续费怎么收取", "keywords": ["手续费"]},
    {"question": "转赠需要满足什么条件", "keywords": ["转赠", "实名"]},
]


def evaluate(rag_service, dataset: list[dict] | None = None) -> EvalReport:
    dataset = dataset or DEMO_DATASET
    try:
        return _ragas_eval(rag_service, dataset)
    except Exception as exc:  # noqa: BLE001 - ragas 缺失/未配置 → 启发式降级
        logger.info("RAGAS 不可用，使用启发式评测：%s", exc)
        return _heuristic_eval(rag_service, dataset)


def _ragas_eval(rag_service, dataset: list[dict]) -> EvalReport:
    import ragas  # noqa: F401  # 仅探测是否安装；真实集成需配置评测 LLM

    # 生产接入点：构造 ragas Dataset(question, answer, contexts, ground_truth)
    # 并调用 ragas.evaluate([...metrics])。此处缺省抛出以走启发式，避免空跑评测 LLM。
    raise NotImplementedError("RAGAS 已安装，请在此接入评测 LLM 后启用真实评测")


def _heuristic_eval(rag_service, dataset: list[dict]) -> EvalReport:
    recalls, precisions, faiths, details = [], [], [], []
    for item in dataset:
        q = item["question"]
        kws = item.get("keywords", [])
        ans = rag_service.answer(RagQueryRequest(question=q))
        src_texts = [s.text for s in ans.source_documents]
        joined = " ".join(src_texts)

        hit = sum(1 for k in kws if k in joined)
        recall = (hit / len(kws)) if kws else (1.0 if src_texts else 0.0)
        relevant = sum(1 for t in src_texts if any(k in t for k in kws))
        precision = (relevant / len(src_texts)) if src_texts else 0.0
        faith = 1.0 if ans.refused else faithfulness_score(ans.answer, src_texts)

        recalls.append(recall)
        precisions.append(precision)
        faiths.append(faith)
        details.append(
            {"question": q, "recall": round(recall, 3), "precision": round(precision, 3),
             "faithfulness": round(faith, 3), "refused": ans.refused}
        )

    def _avg(xs):
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    faith_avg = _avg(faiths)
    return EvalReport(
        samples=len(dataset),
        context_recall=_avg(recalls),
        context_precision=_avg(precisions),
        faithfulness=faith_avg,
        hallucination_rate=round(1.0 - faith_avg, 4),
        detail=details,
    )


def main() -> None:
    from app.bootstrap import build_runtime

    runtime = build_runtime()
    report = evaluate(runtime.rag_service)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
