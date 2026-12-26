# 上網判斷模型的資料

`eval_routing.json`：160 句人工驗收題（dev 40、test 120），不進訓練。`raw/` 由
`python tranning/search_intent_data.py --download` 下載，不進版控：

| 檔案 | 來源 | 授權 | 用途 |
|---|---|---|---|
| drcd_*.json | DRCD 台達閱讀理解資料集 | CC BY-SA 3.0 | 要上網；另用來評估挑句子 |
| squad_dev.parquet | SQuAD | CC BY-SA 4.0 | 要上網 |
| nq_train.parquet | NQ-open（真實 Google 查詢） | CC BY-SA 3.0 | 要上網 |
| webqa_train.json、baike_valid.json | WebQA、百科問答（真人提問） | Apache 2.0 | 要上網 |
| lccc_valid.jsonl.gz | LCCC 中文閒聊 | MIT | 不用上網 |
| goemotions.parquet | GoEmotions | Apache 2.0 | 不用上網 |

授權欄是 Hugging Face 頁面的標示。另混入 `data/dialogue/pairs.json`、`data/context_dialogues_v2/train.json` 與程式內的句型樣板。
