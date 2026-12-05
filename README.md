# Multimodal Conversational AI for E-commerce

GenAI Principles 课程 Project II。这是一个多模态电商客服聊天机器人，用 CLIP 做图文检索，用开源 LLM（Llama-3.1）生成回答，用 Streamlit 做界面。

```
query (text / image) ──► strip question filler
      │
      ▼
 CLIP encoder ──► FAISS text index  ─┐
                  FAISS image index ─┼─► candidates ──► score fusion + hubness penalty + dedup ──► top-k products
 BM25 keywords (text queries only) ──┘
                                                          │
                                   prompt template (zero/few-shot) + history
                                                          │
                                                          ▼
                                                 Llama-3.1 (Ollama / API)
                                                          │
                                                          ▼
                                                 Streamlit chat UI
```

## 目录

| 路径 | 作用 | 对应作业部分 |
|---|---|---|
| `src/config.py` | 路径、模型名、描述字段 | — |
| `src/preprocess.py` | 清洗 CSV，拼商品描述 | Part 1 |
| `src/download_images.py` | 下载商品图片 | Part 1 |
| `src/embed.py` | CLIP 嵌入 + FAISS 索引 | Part 2 |
| `src/retriever.py` | 混合检索：CLIP 图文相似度 + BM25 关键词，加权融合 + hubness 校正 + 去重 | Part 2 |
| `src/evaluate.py` | Recall@1/5/10、Accuracy、MRR；`--sweep-gamma` 用来调 BM25 权重 | Part 2 评估 |
| `src/answer_eval.py` | 回答质量：zero / one / few-shot 对比，LLM-as-judge 打分 | Part 3 评估 |
| `src/prompts.py` | zero / one / few-shot 模板 | Part 3 |
| `src/llm.py` | LLM 客户端（Ollama 或 OpenAI 兼容 API） | Part 3 |
| `src/rag.py` | 意图识别 → 检索 → 生成 | Part 3 |
| `app.py` | Streamlit 界面 | Part 4 |
| `notebooks/` | EDA、实验 | — |
| `report/` | 报告、文档 | 交付物 |

## 运行步骤

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env    # 然后编辑 .env 选择 LLM 后端
```

1. 从 Kaggle 下载 **Amazon Product Dataset 2020**，把 CSV 放进 `data/raw/`
2. `python -m src.preprocess --eda`：清洗数据，输出 `data/processed/products.parquet`
3. `python -m src.download_images`：下载图片（约 1 万张，可以先加 `--limit 500` 试跑）
4. `python -m src.embed`：生成 CLIP 嵌入，建 FAISS 索引
5. `python -m src.evaluate --n 500`：检索评估
   - 回答质量评估在第 6 步之后跑（需要 LLM）：`python -m src.answer_eval`，约 20 分钟
6. 启动 LLM：
   - 本地：安装 [Ollama](https://ollama.com)，然后运行 `ollama pull llama3.1:8b`
   - 或者在 `.env` 里设 `LLM_BACKEND=openai`，再填 Groq 或 Together 的 key
7. `streamlit run app.py`

## 当前结果（1000 个商品抽样，`python -m src.evaluate --n 1000`）

最终打分公式（文字查询）：`CLIP 文本相似度 − 0.5·hubness + 0.5·CLIP 跨模态相似度 + 0.5·BM25 归一化分`

| 查询类型 | R@1 | R@5 | R@10 | MRR | n |
|---|---|---|---|---|---|
| 标题前 6 个词 | 0.910 | 0.981 | 0.990 | 0.939 | 1000 |
| 去掉品牌和数字的标题 | 0.925 | 0.983 | 0.990 | 0.950 | 1000 |
| 自然语言问题（held-out） | 0.900 | 0.975 | 0.975 | 0.927 | 40 |
| 商品自己的图片 | 0.993 | 1.000 | 1.000 | 0.996 | 995 |

"自然语言问题"就是回答质量评估里那 40 道 text 题（例如 "Does the Battat take-apart airplane require batteries?"），检索前会先经过和聊天机器人相同的 `clean_query` 处理。它**不参与调参**，只用来验证最终效果。

### 调参过程（可以写进报告）
| 版本 | 标题 R@1 | 去品牌标题 R@1 | 图片 R@1 | 说明 |
|---|---|---|---|---|
| RRF 排名融合 | 0.492 | 0.476 | 0.743 | 只看排名：单一列表里的第一名缺席另一个列表时，会被"两边都中等"的商品挤掉 |
| 相似度加权融合 α=0.5 | 0.707 | 0.614 | 0.996 | 公式为 同模态相似度 + α·跨模态相似度；α 在 {0, 0.25, 0.5, 1, 2} 里搜索得到 |
| + 去重、去掉垃圾名称 | 0.709 | 0.639 | 0.993 | 重复的商品只保留一条 |
| + hubness 校正 β=0.5 | 0.741 | 0.664 | 0.993 | CSLS 思路：减去每个商品和它 10 个最近邻的平均相似度 |
| + BM25 混合检索 γ=0.5 | **0.910** | **0.925** | **0.993** | 自然语言问题 R@1 从 0.725 升到 0.900（held-out）；图片查询不受影响 |

### BM25 权重 γ 怎么选的（`python -m src.evaluate --n 1000 --sweep-gamma`）
| γ | 标题 R@1 | 去品牌标题 R@1 | 自然问题 R@1 | 自然问题 R@5 |
|---|---|---|---|---|
| 0（只用 CLIP） | 0.741 | 0.664 | 0.725 | 0.800 |
| 0.1 | 0.817 | 0.794 | 0.800 | 0.850 |
| 0.3 | 0.891 | 0.889 | 0.900 | 0.975 |
| **0.5** | **0.910** | **0.925** | **0.900** | **0.975** |
| 1.0 | 0.923 | 0.937 | 0.900 | 0.975 |
| 1.5 | 0.922 | 0.937 | 0.925 | 0.975 |

- γ 只在 title 和 noisy 两套题上调，自然问题作为 held-out 验证
- 0.5 之后基本到顶，所以没有选更大的值：这三套题都包含商品名里的词，天然偏向关键词匹配。γ 太大时，模糊查询会掉进关键词陷阱。人工检查 6 条模糊查询的结果：γ=1.0 时，"something to keep kids busy on a long car ride" 按字面匹配到了 "Ride on Toy … Car"
- 意外收获：BM25 让模糊查询也变好了。γ=0 时 "a dinosaur toy" 返回的是蜥蜴和鳄鱼，γ=0.5 时返回的是真正的恐龙玩具；"gift for a toddler who likes music"、"educational science kit" 的结果也明显更准
- 为什么 CLIP 单独不够：CLIP 的文本编码器最多只读 77 个 token，擅长理解大意，不擅长精确匹配型号和品牌（比如 "E-flite 13G"、"DJI Tello"）

### 数据发现
- 有 13 列 100% 为空（Brand Name、List Price、Product Description 等），真正有用的字段只有 Name、Category、Selling Price、About Product、Product Specification、Technical Details
- 约 2/3 的商品是 Toys & Games，几乎没有电子产品，所以作业里的 Galaxy S21、Echo Dot 等示例问题在这个数据集里查不到。系统会诚实地回答"没有相关信息"
- 有 77 组重复商品；部分商品的图片和名称对不上（比如名字是 T 恤，图片却是无人机）
- 9954 / 10001 张图片下载成功

### 踩过的坑
- 用作业例子的原话提问，CLIP 会被"can you show me a picture of"这类句式干扰，所以检索前先去掉这些句式词
- few-shot 示例里写的商品被 LLM 当成真实商品回答出来了。解决办法：示例改用和玩具无关的类别，标注 `[FORMAT EXAMPLE]`，并在 system prompt 里禁止引用示例中的商品
- transformers 5.x 里 `get_text_features` 不再直接返回 tensor（已做兼容处理）
- Ollama 默认上下文只有 4096 token，已调到 8192
- "show me" 类问题：界面展示的是前 3 个商品的图片，但 LLM 的文字回答描述的是第 4 个。现在会在问题后面附一句说明，告诉模型 [1]–[3] 的图片会展示给用户，让它介绍这三个

## 回答质量评估（`python -m src.answer_eval`）

题库共 60 题，固定保存在 `data/processed/answer_eval_questions.json`，每种模式都用同一套题：
- **text（40 题）**：随机抽商品，让 LLM 根据商品描述写一个"顾客会问的问题 + 参考答案"，问题里必须写出商品名
- **image（10 题）**：用商品自己的图片提问"What is this product and what is it used for?"
- **unanswerable（10 题）**：问目录里没有的商品（Galaxy S21、AirPods Pro、Dyson V11……），检验机器人会不会编造

评分：Llama-3.1-8B 当裁判，能看到正确商品的描述、参考答案和机器人实际看到的检索结果，打出三项 1–5 分：correctness（答对没有）、faithfulness（有没有编造内容）、relevance（有没有切题）。

最终版本（CLIP + BM25 混合检索）：

| 模式 | 类型 | 检索命中 | 正确性 | 忠实度 | 相关性 | 拒答率 | 幻觉率 |
|---|---|---|---|---|---|---|---|
| zero-shot | text | 0.97 | **4.65** | 4.90 | 4.88 | – | – |
| one-shot | text | 0.97 | 4.58 | 4.85 | 4.82 | – | – |
| few-shot | text | 0.97 | 4.60 | 4.82 | 4.82 | – | – |
| zero-shot | image | 1.00 | 4.90 | 5.00 | 5.00 | – | – |
| one-shot | image | 1.00 | 4.80 | 5.00 | 5.00 | – | – |
| few-shot | image | 1.00 | **5.00** | 5.00 | 5.00 | – | – |
| 三种模式 | unanswerable | – | – | – | – | **1.00** | **0.00** |

**混合检索前后对比**（同一套 60 题，zero-shot）：

| | 只用 CLIP | CLIP + BM25 |
|---|---|---|
| text 检索命中率 | 0.80 | **0.975** |
| text 正确性 | 4.10 | **4.65** |
| text 相关性 | 4.38 | **4.88** |
| 检索没命中的题数（40 题中） | 8 | 1 |

只用 CLIP 时的原始结果保存在 `data/processed/answer_eval_*_clip_only.*`。

延迟：在 GPU 空闲时每题约 3 秒。最后这次评估时，电脑同时开着游戏客户端等占用 GPU 的程序，每题慢到了 9–10 秒，所以这次的延迟数字不具参考性。BM25 本身每次查询只多花约 6 ms（实测）。

**结论**
- **检索曾经是瓶颈，混合检索之后基本解决了。** 只用 CLIP 时：命中时正确性约 4.65，没命中时只有约 2.0，40 题里漏了 8 题（问题里带了 "batteries"、"material" 这类属性词，或者型号和品牌需要精确匹配）。加上 BM25 后只漏 1 题（"What material is the MightySkins skin made of?"，这个问题本身太含糊，MightySkins 有上百款）
- **三种 prompt 模式最终几乎打平。** 这是逐步修改 prompt 之后的结果。修改前的小样本里，few-shot 的图片题正确性只有 2.7（见下）
- **从不编造。** 10 道"目录里没有"的题全部正确拒答，幻觉率为 0。few-shot 的拒答更长（平均 11 词，会顺带推荐替代品），zero-shot 只有 5 词
- **裁判偏严。** 人工抽查了 2 个"检索命中但得分 ≤ 3"的案例，都是裁判误判（比如"3 3/4 inches tall"回答尺寸问题却只给了 2 分），所以真实正确性可能略高于表中数字。另外裁判和生成用的是同一个模型，存在自我偏好；可以设置环境变量 `JUDGE_MODEL` 换成别的模型做裁判

### Prompt 迭代过程（小样本 5 道 text + 3 道 image，可以写进报告）
| 版本 | image 正确性（zero / one / few） | 发现 |
|---|---|---|
| 初版 | 4.5 / 2.0 / 2.5 | 检索 top-1 是对的，但 LLM 描述了 [2]、[3] 号商品 |
| 加提示"[1] 是最接近的匹配" | 5.0 / 5.0 / 2.7 | zero-shot 和 one-shot 好了；few-shot 仍然出错（示例全是文字题），而且这条提示让 text 题在正确商品排第 5 时也去答 [1] |
| 再加一个图片题 few-shot 示例 | – / – / 2.7 | 没用，仍然描述错误的商品 |
| **改结构**：单独放一个 IDENTIFIED PRODUCT 区块，其余商品放进 OTHER SIMILAR PRODUCTS；text 题去掉"[1] 最好"的提示 | **5.0 / 5.0 / 5.0** | 对 8B 模型来说，调整上下文结构比加文字指令可靠得多 |

另外，题目生成本身也迭代过：初版生成的问题写成"What is the material of **this** piggy bank?"，没指明是哪个商品，根本检索不到；参考答案有时只写一个字段名 "About Product"。现在要求问题必须包含品牌和商品类型，禁止用 this / these / it 指代，参考答案至少 6 个词，不合格就重新生成。

## 待做 / 可做的实验
- [ ] Part 1：比较不同 `DESCRIPTION_FIELDS` / `embed_text` 组合对 Recall 的影响
- [ ] Part 2：比较 CLIP ViT-B/32 和 ViT-L/14
- [x] Part 2：比较 RRF 和相似度融合（见上表）
- [ ] Part 2：用 LLM 生成自然语言问题，作为更真实的测试集
- [x] Part 3：比较 zero-shot / few-shot 的回答质量（LLM-as-judge，见上）
- [ ] Part 3：换一个更强的裁判模型，或者人工标注 30 题来校准裁判
- [x] Part 2：混合检索（CLIP + BM25 关键词），见上
- [ ] Part 2：再加一个 cross-encoder reranker，或者在检索前用 LLM 改写查询，解决"car ride"这类语义查询的问题
- [ ] Part 3（加分）：用视觉语言模型（LLaVA / Llama-3.2-Vision）给上传的图片生成描述，再参与检索
- [ ] 报告：架构图、困难与解决办法、未来改进方向
