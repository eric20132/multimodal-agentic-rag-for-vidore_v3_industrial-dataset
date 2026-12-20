# Industrial English 最終檢索結果

評估範圍：完整 5,244 頁文件、283 題英文問題。每題將 EVIE 前 20 頁交給 Qwen3-VL-Reranker-8B 重排，原第 21–50 頁保持不變。5,660 組 query–page 評分全部完成，其中 4,520 組沿用已驗證的 Dev 結果。

使用固定版本 ViDoRe 官方 evaluator 計算；這是排名結果的離線評分，未包含 generation、延遲評估或排行榜提交。

## 全部 283 題

| 指標 | EVIE | EVIE + Qwen3-VL-Reranker-8B |
| --- | ---: | ---: |
| nDCG@5 | 0.6006 | 0.6265 |
| nDCG@10 | 0.6130 | 0.6346 |
| Recall@5 | 0.5405 | 0.5501 |
| Recall@10 | 0.6259 | 0.6330 |
| Recall@20 | 0.7209 | 0.7209 |
| Recall@50 | 0.8199 | 0.8199 |
| Precision@10 | 0.2053 | 0.2099 |
| MRR（回傳前 50 頁） | 0.7229 | 0.7544 |

重排只更動前 20 頁的順序，所以 Recall@20 與 Recall@50 不變。MRR 使用官方 `recip_rank`，依提供的前 50 頁計算，不是先前報表的 MRR@10。

## 分組 nDCG@10

| 問題分組 | EVIE | EVIE + 8B |
| --- | ---: | ---: |
| Dev：226 題 | 0.6297 | 0.6547 |
| 原保留 Eval：57 題 | 0.5467 | 0.5548 |

先前的 0.6547 是 Dev 226 題結果；完整英文集應報告 0.6346。原保留 57 題也有改善，但分數低於 Dev。這些差異尚未做統計顯著性檢定；57 題現在已經評估過，後續若據此調參，就不能再視為未見的最終測試集。

## 與選定公開實驗比較

| 方法 | Industrial English nDCG@10 |
| --- | ---: |
| 公開 EVIE | 0.6132 |
| 本專案 EVIE | 0.6130 |
| 本專案 EVIE + Qwen3-VL-Reranker-8B | 0.6346 |
| 公開 EVIE + JEV-27B-VL | 0.6357 |
| 公開 VisAgentRet | 0.6395 |

本專案比公開 JEV 結果低約 0.0011，比 VisAgentRet 低約 0.0049，尚未超過這兩個公開方法。評估的語言範圍與官方計分方式已對齊，但模型 revision、圖片處理與檢索設定仍可能不同。這不是目前完整排行榜名次或統計顯著性的宣稱。

公開實驗來源：[Pure Vision ViDoRe v3](https://huggingface.co/blog/Ryenhails/pure-vision-vidore-v3)。

## 可追溯檔案

- 原始完整指標：`data/results/official-industrial-english/official_results.json`
- 指標表：`data/results/official-industrial-english/comparison.csv`
- 固定評估設定：`data/results/official-industrial-english/frozen_protocol.json`
- 官方 evaluator commit：`a70f23af8bb3b33efe8a4a6c6c15a6e2d978035e`
- 本機重新計分：`uv run python scripts/official_benchmark.py evaluate`，不呼叫 Modal GPU。
