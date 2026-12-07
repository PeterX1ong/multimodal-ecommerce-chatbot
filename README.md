# Multimodal Conversational AI for E-commerce

GenAI Principles 课程 Project II。这是一个多模态电商客服聊天机器人，用 CLIP 做图文检索，用开源 LLM（Llama-3.1）生成回答，用 Streamlit 做界面。

```
query (text / image) ──► strip question filler + extract filters (price: rules, category: LLM)
      │
      ▼
 CLIP encoder ──► FAISS text index  ─┐
                  FAISS image index ─┼─► candidates (or all products passing the filters)
                                     │        ──► score fusion + hubness penalty + dedup
 BM25 keywords (text queries only) ──┘                                    │
                                          cross-encoder rerank of top 30 (text queries only)
                                                                          │
                                                                   top-k products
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
| `src/retriever.py` | 混合检索：CLIP 图文相似度 + BM25 关键词，加权融合 + hubness 校正 + 去重 + 重排序 | Part 2 |
| `src/rerank.py` | cross-encoder 重排序模型（ms-marco-MiniLM-L-6-v2） | Part 2 |
| `src/filters.py` | 从问题里提取价格（正则）和类别（LLM）过滤条件 | Part 2/3 |
| `src/filter_eval.py` | 过滤条件评估：36 道人工标注题的提取准确率 + 结果是否满足条件 | Part 3 评估 |
| `src/evaluate.py` | Recall@1/5/10、Accuracy、MRR、nDCG@10、延迟；`--sweep-gamma` / `--sweep-delta` 调权重，`--ablation` 做消融对比 | Part 2 评估 |
| `src/answer_eval.py` | 回答质量：zero / one / few-shot 对比，LLM-as-judge 打分（裁判默认 Qwen2.5-7B，和回答模型不同） | Part 3 评估 |
| `src/prompts.py` | zero / one / few-shot 模板 | Part 3 |
| `src/llm.py` | LLM 客户端（Ollama 或 OpenAI 兼容 API） | Part 3 |
| `src/rag.py` | 意图识别 → 检索 → 生成 | Part 3 |
| `app.py` | Streamlit 界面（本地和 Streamlit Cloud 通用） | Part 4 |
| `deploy/` | Hugging Face Spaces 部署文件（备用） | — |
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
   - 评估用：`python -m src.download_images --second` 下载每个商品的第 2 张图（不进索引，只当考题）
4. `python -m src.embed`：生成 CLIP 嵌入，建 FAISS 索引
5. `python -m src.evaluate --n 500`：检索评估
   - 回答质量评估在第 6 步之后跑（需要 LLM）：`python -m src.answer_eval`，约 20–30 分钟
6. 启动 LLM：
   - 本地：安装 [Ollama](https://ollama.com)，然后运行 `ollama pull llama3.1:8b`；评估用的裁判模型再运行 `ollama pull qwen2.5:7b`
   - 或者在 `.env` 里设 `LLM_BACKEND=openai`，再填 Groq 或 Together 的 key
7. `streamlit run app.py`

## 在线部署（Streamlit Community Cloud）

**在线演示：https://multimodal-shopping.streamlit.app/**

仓库里已经带上了在线版需要的数据（`products.parquet` 和两个 FAISS 索引，约 50MB）。商品图片约 500MB 没有上传，在线版直接显示亚马逊的图片链接。

部署步骤：
1. 用 GitHub 账号登录 [share.streamlit.io](https://share.streamlit.io)，点 **Create app** → **Deploy a public app from GitHub**
2. Repository 选这个仓库，Branch 选 `main`，Main file path 填 `app.py`
3. **Advanced settings**：Python 选 3.12，在 Secrets 里粘贴下面的内容（换成自己的 Groq key）：
   ```toml
   LLM_BACKEND = "openai"
   OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
   OPENAI_API_KEY = "gsk_..."
   OPENAI_MODEL = "qwen/qwen3.8-27b"
   REASONING_EFFORT = ""
   CONTEXT_CHARS = "700"
   ```
4. 点 **Deploy**。第一次构建要装 PyTorch，约 5–10 分钟

在线版和本地评估版的区别（报告里要注明）：
- **LLM 不同**：本地评估用 Llama-3.1-8B（Ollama）。Groq 在 2026 年对免费账号停用了 `llama-3.1-8b-instant`，所以在线版用同样开源（open-weight）的 `qwen/qwen3.8-27b`。也试过 `openai/gpt-oss-20b`（更快），但它不遵守“只说描述里写了的用途”这条规则：8 次里几乎每次都把 Ty Slush 泳池拖鞋（pool slides）说成水滑梯；Qwen 8 道图片题全部没有编造
- **上下文更短**：Groq 免费额度大约每分钟 8000 token，所以每个商品描述只放前 700 个字符（评估时是 1500）。遇到限流时程序会自动等待重试，连续提问时偶尔会慢几秒
- **只用 CPU**：实测内存峰值约 1.8GB，在 Streamlit 免费版上限（约 2.7GB）以内。一段时间没人访问会休眠，再打开要等约 1 分钟

`deploy/` 目录里还有一套 Hugging Face Spaces（Docker）的部署文件，不过 Hugging Face 现在要 PRO 订阅才能跑 Docker Space，所以没用。

## 当前结果（1000 个商品抽样，`python -m src.evaluate --n 1000`）

最终打分公式（文字查询）：
1. 第一阶段：`CLIP 文本相似度 − 0.5·hubness + 0.5·CLIP 跨模态相似度 + 0.5·BM25 归一化分`
2. 第二阶段：前 30 个商品再加 `1.0·cross-encoder 归一化分`，重新排序

| 查询类型 | R@1 | R@5 | R@10 | MRR | nDCG@10 | ms/查询 | n |
|---|---|---|---|---|---|---|---|
| 标题前 6 个词 | 0.935 | 0.984 | 0.991 | 0.955 | 0.964 | 47 | 1000 |
| 去掉品牌和数字的标题 | 0.948 | 0.987 | 0.994 | 0.965 | 0.972 | 53 | 1000 |
| 自然语言问题（held-out） | 0.925 | 0.975 | 0.975 | 0.946 | 0.953 | 49 | 40 |
| **商品的第 2 张图（真实识图）** | **0.426** | **0.542** | **0.598** | 0.476 | 0.505 | 10 | 697 |
| 商品自己的图片（只做基本检查） | 0.993 | 1.000 | 1.000 | 0.996 | 0.997 | 13 | 995 |

- "自然语言问题"就是回答质量评估里那 40 道 text 题（例如 "Does the Battat take-apart airplane require batteries?"），检索前会先经过和聊天机器人相同的 `clean_query` 处理。它**不参与调参**，只用来验证最终效果。
- **图片要看第 2 张图那一行。** 数据集的 `Image` 列里每个商品有多张图（用 `|` 隔开）。第 1 张进了索引，再拿它去搜等于"拿答案对答案"，0.993 说明不了识图能力。第 2 张图（不同角度、包装、场景）从没进过索引，拿它去搜才接近用户自己拍照上传。和第 1 张几乎一样的 171 对已排除。
- 第 2 张图 R@1 只有 0.43，主要原因：很多第 2 张图是尺寸图、包装盒、使用场景或细节特写，和主图差别很大；而且数据集里同系列商品很多（比如几百款 MightySkins 贴纸），外观很像。组员版本用同样方法测得 0.40 / 0.56（R@1 / R@10），水平相当。

### 消融对比（`python -m src.evaluate --n 1000 --ablation`）
每一行在上一行基础上加一个组件：

| 方法 | 标题 R@1 | 去品牌标题 R@1 | 第 2 张图 R@1 | 自然问题 R@1 | 自然问题 R@10 |
|---|---|---|---|---|---|
| CLIP 图文加权融合 | 0.709 | 0.639 | 0.426 | 0.700 | 0.775 |
| + hubness 校正 | 0.741 | 0.664 | 0.426 | 0.725 | 0.800 |
| + BM25（混合检索） | 0.910 | 0.925 | 0.426 | 0.900 | 0.975 |
| **+ cross-encoder 重排序** | **0.935** | **0.948** | 0.426 | **0.925** | 0.975 |

hubness、BM25 和重排序都只作用于文字查询，所以图片那一列不变。贡献最大的是 BM25。

### 调参过程（可以写进报告）
| 版本 | 标题 R@1 | 去品牌标题 R@1 | 图片 R@1 | 说明 |
|---|---|---|---|---|
| RRF 排名融合 | 0.492 | 0.476 | 0.743 | 只看排名：单一列表里的第一名缺席另一个列表时，会被"两边都中等"的商品挤掉 |
| 相似度加权融合 α=0.5 | 0.707 | 0.614 | 0.996 | 公式为 同模态相似度 + α·跨模态相似度；α 在 {0, 0.25, 0.5, 1, 2} 里搜索得到 |
| + 去重、去掉垃圾名称 | 0.709 | 0.639 | 0.993 | 重复的商品只保留一条 |
| + hubness 校正 β=0.5 | 0.741 | 0.664 | 0.993 | CSLS 思路：减去每个商品和它 10 个最近邻的平均相似度 |
| + BM25 混合检索 γ=0.5 | 0.910 | 0.925 | 0.993 | 自然语言问题 R@1 从 0.725 升到 0.900（held-out）；图片查询不受影响 |
| + cross-encoder 重排序 δ=1.0 | **0.935** | **0.948** | **0.993** | 自然问题 R@1 0.900 → 0.925（40 题里多对 1 题）；每次查询多约 35 ms |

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

### 重排序权重 δ 怎么选的（`python -m src.evaluate --n 1000 --sweep-delta`）
| δ | 标题 R@1 | 去品牌标题 R@1 | 自然问题 R@1 | ms/查询 |
|---|---|---|---|---|
| 0（不重排） | 0.910 | 0.925 | 0.900 | 14 |
| 0.3 | 0.923 | 0.944 | 0.900 | 42 |
| 0.5 | 0.927 | 0.942 | 0.900 | 41 |
| **1.0** | **0.935** | **0.948** | **0.925** | 52 |
| 2.0 | 0.939 | 0.947 | 0.900 | 50 |
| 100（只看重排序分） | 0.945 | 0.949 | 0.875 | 49 |

- 重排序模型是 `cross-encoder/ms-marco-MiniLM-L-6-v2`：把问题和商品文字放在一起读，判断这个商品是不是答案。比 CLIP / BM25 准，但每对都要跑一次模型，所以只重排前 30 个
- 用"加权混合"而不是"直接用重排序分替换"：只看重排序分时标题题略好，但自然问题掉到 0.875，说明第一阶段的分数（尤其是 CLIP 和 BM25 的证据）仍然有用
- δ 在 0.75–1.0 之后基本到顶，选 1.0。和 γ 一样只在标题两套题上调
- 已知局限：ms-marco 模型偏向字面匹配，"something to keep kids busy on a long car ride" 仍然会排出 Ride-on 玩具车
- 对比组员版本：他们用 MiniLM + BM25 + RRF + 重排序，每次查询约 550 ms；我们约 50 ms

### 价格 / 类别过滤（`python -m src.filter_eval`）
顾客经常会带条件问："LEGO sets under $20"、"baby products between $10 and $15"。

**怎么提取：**
- **价格用正则，不用 LLM**：结果确定、几乎零延迟、容易测试。支持 under / below / less than / up to / over / at least / between … and … / $10-$15 / "20 dollars or less" / "budget of 100" 等说法。数字只有带 `$`、货币单位，或者问题里提到 price / cost / budget 时才算价格，所以 "toys for kids under 5"（年龄）、"1000 piece puzzle"、"up to 4 players" 都不会被当成价格
- **类别用 LLM**，但只在问题里出现"部门类"词（baby products、office、kitchen、clothing……）时才调用，平时不多花时间。LLM 只能从目录里的 24 个顶级类别里选，而且只有顾客明确说了部门才设置。规则做不到这一点：比如 "play kitchen set" 其实是玩具，不属于 Home & Kitchen；"baby doll" 也在 Toys & Games 里
- "toys" 故意不算部门词：Toys & Games 占了 2/3 的目录，加这个过滤没有意义，还会让几乎每个问题都多一次 LLM 调用
- 价格那段话会从检索文本里删掉，免得 "$20" 干扰 CLIP / BM25

**怎么检索：** 有过滤条件时，**所有满足条件的商品都参与打分**（精确计算，约 50–90 ms），而不是只在 FAISS 候选里筛，所以不会因为符合条件的商品不在候选池里而漏掉。如果一个都不满足，就先放宽类别、再放宽价格，并让 LLM 明确告诉用户"没有完全符合的，这些是最接近的"。界面上会显示当前用了哪些过滤条件。

**结果：**

| 指标 | 结果 |
|---|---|
| 价格提取完全正确 | **36/36（1.000）** |
| 类别提取完全正确 | 35/36（0.972），唯一错的是 "pet supplies for a cat" 没识别出 Pet Supplies |
| 前 5 个结果满足条件的比例（24 道带条件的题） | 不过滤 0.450 → **过滤 1.000** |
| 提取耗时 | 平均约 0.9 秒/题（全部来自类别的 LLM 调用；价格提取约 0 ms） |

- 36 道题包括：纯价格、价格陷阱（年龄、片数、人数、尺寸）、明确的部门、听起来像部门的玩具（play kitchen、baby doll、toy tool set）、以及没有条件的普通问题。组员版本用 LLM 同时提取价格和类别，36 题对了 35 题
- 注意：这套题是开发过滤功能时我们自己写的，正则规则也是照着类似的说法写的，所以 1.000 偏乐观。真实用户的说法会更多样
- 已知局限：没有价格的商品（1.5%）不会出现在价格过滤结果里；Uncategorized 的商品（8%）不会出现在类别过滤结果里；数据里有错误价格（比如一辆平衡车标价 $1.00）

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
- 问"这是什么、怎么用"时，模型会自己编使用步骤（比如给 RC 车零件写 1-2-3-4 安装步骤，说泳池拖鞋可以"在水面上滑行"），商品描述里其实没有这些。修法：system prompt 规定只能复述描述里写了的用途和步骤，没写就直说；图片问题里识别出的那个商品给完整描述（其他商品仍然截短）；还发现 few-shot 的图片示例本身就在"推测用途"（描述里没写"切菜"，示例回答却写了），也一并改掉。改完后 8 道图片题里编造的步骤基本消失；Llama 变得偏保守，有时描述里提到了说明书也会说"没有使用说明"
- 图片评估一开始用的是索引里的同一张图，R@1 = 0.993 太乐观。改用第 2 张图后只有 0.43，这才是真实水平
- 价格过滤加上之后，"Show me LEGO sets under $20" 的图片展示的是前 3 个商品，文字却挑了 5 个里最便宜的 3 个来介绍。光加指令不够，最后改成"给图片的请求只把那 3 个商品交给 LLM"，从结构上保证文字和图片一致
- 本地评估时如果同时开着游戏，GPU 被占用，Ollama 请求会超时导致整轮评估作废。现在请求会自动重试，并且先把所有回答存成检查点，可以用 `--judge-only` 只重新打分

## 回答质量评估（`python -m src.answer_eval`）

题库共 60 题，固定保存在 `data/processed/answer_eval_questions.json`，每种模式都用同一套题：
- **text（40 题）**：随机抽商品，让 LLM 根据商品描述写一个"顾客会问的问题 + 参考答案"，问题里必须写出商品名
- **image（10 题）**：上传商品图片提问"What is this product and what is it used for?"。**优先用第 2 张图**（10 题里 7 题有可用的第 2 张图，其余 3 题只能用索引里那张），结果 CSV 的 `image_source` 列记录用的是哪张
- **unanswerable（10 题）**：问目录里没有的商品（Galaxy S21、AirPods Pro、Dyson V11……），检验机器人会不会编造

评分：**裁判是 Qwen2.5-7B，和生成回答的 Llama-3.1-8B 不是同一个模型**，避免"自己给自己打分"。裁判能看到正确商品的描述、参考答案和机器人实际看到的检索结果，打出三项 1–5 分：correctness（答对没有）、faithfulness（有没有编造内容）、relevance（有没有切题）。评估先用 Llama 生成全部回答（存成检查点），再统一让 Qwen 打分，免得两个模型在 8GB 显存里来回切换。

最终版本（CLIP + BM25 + 重排序，Qwen 当裁判）：

| 模式 | 类型 | 检索命中 | 正确性 | 忠实度 | 相关性 | 拒答率 | 幻觉率 |
|---|---|---|---|---|---|---|---|
| zero-shot | text | 0.97 | **4.78** | 4.78 | 4.97 | – | – |
| one-shot | text | 0.97 | 4.75 | 4.78 | 4.97 | – | – |
| few-shot | text | 0.97 | 4.72 | 4.78 | 4.90 | – | – |
| zero-shot | image | 0.80 | 3.70 | 3.80 | 3.80 | – | – |
| one-shot | image | 0.80 | 3.80 | 3.80 | 3.80 | – | – |
| few-shot | image | 0.80 | 3.80 | 3.80 | 3.80 | – | – |
| 三种模式 | unanswerable | – | – | – | – | **1.00** | **0.00** |

**换裁判前后对比**（同一批 180 个回答，分别让两个裁判打分，`--judge-only`）：

| | Qwen2.5-7B 裁判 | Llama-3.1-8B 裁判（自己评自己） | 两个裁判打分完全一致的比例 |
|---|---|---|---|
| 正确性（text + image） | 4.55 | 4.47 | 81% |
| 忠实度 | 4.58 | 4.76 | 91% |
| 相关性 | 4.72 | 4.73 | 93% |
| 拒答率 / 幻觉率 | 1.00 / 0.00 | 1.00 / 0.00 | – |

- **自我偏好很小。** Llama 给自己的回答打的正确性反而略低；只有忠实度高了 0.18。所以之前用 Llama 自评得到的结论基本成立
- **两个裁判都会误判。** 人工抽查 Qwen 打低分的 2 道 text 题，回答其实都是对的：Battat 飞机"需要 2 节 AA 电池"（参考答案也是这么写的）被打 3 分；Funko 公仔"3 3/4 英寸高"（商品描述原文）被打 3 分、忠实度 1 分。所以表中数字是偏保守的估计
- 两个裁判的原始结果：`answer_eval_results.csv`（Qwen）和 `answer_eval_results_selfjudge.csv`（Llama）

**混合检索前后对比**（同一套 60 题，zero-shot，Llama 裁判，image 题当时用的是索引里的图）：

| | 只用 CLIP | CLIP + BM25 |
|---|---|---|
| text 检索命中率 | 0.80 | **0.975** |
| text 正确性 | 4.10 | **4.65** |
| text 相关性 | 4.38 | **4.88** |
| 检索没命中的题数（40 题中） | 8 | 1 |

原始结果分别保存在 `answer_eval_*_clip_only.*` 和 `answer_eval_*_llama_judge.*`。

延迟：每题约 4 秒（Llama-3.1-8B 本地生成）。评估时电脑上同时开着游戏，实际空闲时会更快。检索本身每次约 50 ms。

**结论**
- **文字问题基本解决了。** 检索命中率 0.975，正确性约 4.75。唯一没命中的是 "What material is the MightySkins skin made of?"，这个问题本身太含糊，MightySkins 有上百款
- **图片问题是现在最弱的地方。** 改用第 2 张图后，图片题正确性从约 5.0 降到约 3.8，和检索评估里第 2 张图 R@1 = 0.43 一致。10 题里：2 题检索没找到（画笔、生日横幅），1 题正确商品在前 5 但不在第 1，LLM 按第 1 个回答了；其余 7 题都答对了。要改进得从识图入手（更大的 CLIP 模型，或者用视觉语言模型先描述图片）
- **三种 prompt 模式几乎打平。** 这是逐步修改 prompt 之后的结果。修改前的小样本里，few-shot 的图片题正确性只有 2.7（见下）
- **从不编造。** 10 道"目录里没有"的题全部正确拒答，幻觉率为 0。few-shot 的拒答更长（平均 8 词，会顺带推荐替代品），zero-shot 只有 5 词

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
- [x] Part 2：用 LLM 生成自然语言问题，作为更真实的测试集（40 道 natural 题）
- [x] Part 2：用第 2 张图做公平的图片检索评估
- [x] Part 3：比较 zero-shot / few-shot 的回答质量（LLM-as-judge，见上）
- [x] Part 3：换一个不同的裁判模型（Qwen2.5-7B），并和自评结果对比
- [ ] Part 3：人工标注 30 题来校准裁判（两个裁判都抽到过误判）
- [x] Part 2：混合检索（CLIP + BM25 关键词），见上
- [x] Part 2：cross-encoder 重排序（见上）
- [x] Part 2/3：价格和类别过滤（见上）
- [ ] Part 3：回答评估题库里加入带过滤条件的问题、对比题和推荐题
- [ ] Part 2：检索前用 LLM 改写查询，解决"car ride"这类语义查询的问题（重排序没解决）
- [ ] Part 2：提升第 2 张图的识图效果（CLIP ViT-L/14，或者用多张图建索引）
- [ ] Part 3（加分）：用视觉语言模型（LLaVA / Llama-3.2-Vision）给上传的图片生成描述，再参与检索
- [ ] 报告：架构图、困难与解决办法、未来改进方向
