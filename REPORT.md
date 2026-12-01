# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trần Quốc Tuấn · **MSSV:** 2A202603561 · **Provider / model:** `LLM_PROVIDER=openai` (qua 9router), `MODEL_STRONG=cx/gpt-5.6-terra`, `MODEL_FAST=cx/gpt-5.6-luna`. Chi phí trong báo cáo là quy đổi theo giá API OpenAI (Terra $2 / $12, Luna $0.20 / $1.20 mỗi 1M token vào / ra); thực tế $0 qua gói ChatGPT/Codex.

## 0. Đọc repo

1. **Công bằng:** mọi hệ thống dùng cùng corpus, cùng 25 câu, cùng gọi `llm.chat()` với cùng hai model và cùng judge. Khi cache hit, `chat()` vẫn cộng lại token và latency gốc, nên hệ thống chạy sau không được lợi. **Token song song:** mỗi thread có bộ đếm `Usage` riêng (`threading.local`); `llm.imap` dùng `_merge` (có `_lock`) cộng token của worker vào bộ đếm của thread gọi.
2. **Metadata:** `url, title, section, prev, next, links, symbols` (+ `slug`, `markdown` do `read_page` thêm). `next` → cạnh `NEXT` (Part 5) và danh sách của `follow_links` (Part 3); `links` → `follow_links` (Part 3) và `LINKS_TO` (Part 5); `symbols` → node `sym:`, cạnh `MENTIONS` / `MEMBER_OF` (Part 5).
3. **Loại câu:** `single_hop` 13, `multi_hop` 4, `cross_component` 3, `aggregation` 2, `unanswerable` 2, `conflict` 1. **Dự đoán:** flat thua ở `multi_hop`, `cross_component`, `conflict`, `aggregation` vì chỉ lấy top-k một lượt, thiếu cầu nối sang trang thứ hai và dễ chỉ thấy một phía mâu thuẫn.

## 1. Khám phá corpus

110 trang, ≈444K ký tự. Số trang / section: timeline-js 24, timeline-react 21, examples 13, features 12, installing 10, basics 8, best-practices 7, integrations 6, about 5, graph-nexus 3, site 1. Dài nhất `graph-nexus-timeline-js-api` (41,246 ký tự), ngắn nhất `examples-teammessages` (105). **17 cặp gần trùng** (Jaccard shingle 5 từ ≥ 0.5), toàn bộ là `timeline-js-*` ~ `timeline-react-*` (cao nhất `handling-time` 0.98). Top symbol: `Chart.load` 12 trang, `Chart.layout` 10, `Chart.foreground` 8; 266 symbol nhưng chỉ 34/110 trang có metadata `symbols`.

**Nhận xét:** (1) trùng lặp và nhiều chunk cùng trang chiếm chỗ top-k: top-6 của `heading` trung bình chỉ có 3.4 trang khác nhau; (2) trang API dài bị cắt thành 17–26 chunk và mất ngữ cảnh cha; (3) thông tin rải và mâu thuẫn: "PDF" ở 12 trang thuộc hơn 5 section, trang PDF Export nói không cần thư viện còn Security / Third-party Libraries nói dùng PDFKit (q11); (4) liên kết dồn về hub `graph-nexus-api` (37 link tới).

## 2. Chunking, BM25, flat RAG

23 câu có gold, chỉ BM25, top-6. `fixed` 499 chunk (trung vị 1,200 ký tự), `heading` 811 chunk (trung vị 388).

| Cấu hình | hit@6 | recall@6 | MRR |
|---|---|---|---|
| `fixed` | 23/23 | 0.92 | 0.86 |
| `heading` | 23/23 | 0.93 | **0.95** |
| `heading`, bỏ breadcrumb | 23/23 | 0.93 | 0.89 |
| `heading`, bỏ tách camelCase/dotted | 23/23 | 0.96 | 0.92 |

| Câu (rank trang gold đầu tiên) | `fixed` | `heading` | bỏ breadcrumb | bỏ camelCase |
|---|---|---|---|---|
| q06 multi_hop | 2 | 1 | 1 | 1 |
| q07 aggregation | 1 | 2 | 3 | 1 |
| q10 cross_component | 3 | 1 | 5 | 2 |
| q11 conflict | 2 | 1 | 1 | 1 |
| q18 multi_hop | 2 | 4 | 3 | 4 |

**Breadcrumb và tokenizer:** hit@6 bão hoà 23/23 ở cả 4 cấu hình, nên khác biệt nằm ở thứ hạng. Breadcrumb thêm từ khoá của tiêu đề cha vào chunk: bỏ breadcrumb, MRR giảm 0.95 → 0.89 (q10 rank 1 → 5). Mặt trái: ở q18, breadcrumb "Alpha, Beta and Deprecated Features > Deprecated features" khớp từ "deprecated" và kéo trang sai chiếm 3/6 vị trí, đẩy gold xuống rank 4. Tách camelCase cho kết quả ngược giả thuyết (bỏ tách: recall 0.96) vì câu hỏi chủ yếu là ngôn ngữ tự nhiên: chỉ 3/25 câu nhắc tên API; khi bỏ tách, q03 và q10 xấu đi (rank 1 → 2) còn q07 tốt lên (2 → 1); chênh lệch recall tương đương chưa tới 1 câu nên chưa kết luận được.

## 3. Agentic loop

`max_steps=4`, judge = fast model. Judge v2 liệt kê trang trong evidence và hướng dẫn khi nào dùng `follow_links` / `open_page` (v1 chỉ dùng `search`: 0 lần `follow_links`).

| Câu | Bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 | 1 | `answer()` | (1) đủ bằng chứng |
| q02 | 3 | `follow_links(integrations-webgl)` → `open_page(integrations-webgl)` → `answer()` | (1) đủ |
| q24 | 4 | `search` → `search` → `follow_links(installing-…)` → `follow_links(installing-…)` | (2) kẹt: lặp hành động → "does not cover" |
| q25 | 4 | `search(Svelte…)` → `follow_links(graph-nexus)` → `open_page(…)` → `search(…)` | (3) hết bước → "does not cover" |

| Hệ thống | Lời gọi (fast + strong) | Token vào | Latency | Chi phí / câu | Recall |
|---|---|---|---|---|---|
| flat | 1.00 (0 + 1) | 999 | 2.7 s | $0.00266 | 0.93 |
| agentic v1 | 2.48 (1.48 + 1) | 2,122 | 6.4 s | $0.00266 | 0.92 |
| agentic v2 | 2.56 (1.56 + 1) | 2,738 | 7.4 s | $0.00302 | 0.92 |

**Chi phí so với flat:** v2 tốn 2.56× lời gọi, 2.74× token vào, 2.7× độ trễ, nhưng chi phí chỉ tăng 14% vì token strong giảm (search đầu k=4) và phần tăng là token fast rẻ. Recall không tăng vì 20/25 câu dừng ngay bước 1; ở q11 judge quá lạc quan (chỉ thấy phía PDFKit). Lợi ích rõ nhất của v2 là q25: v1 bịa cách cài cho Svelte, v2 từ chối đúng. `follow_links` chưa chắc có ích: ở q02 agent mở lại chính trang đã có trong evidence.

## 4. Compiled wiki

110 trang → 22 bài; 16 trang bản sao. **Chi phí index:** 122 lời gọi (≈100 fast + 22 strong), 197,909 / 58,888 token, **$0.58**.

- **Dòng `CONFLICT:`** (topic `export`): *"CONFLICT: PDF export is described as having no dependencies because the PDF writer is built into Nexus. [graph-nexus-features-pdf-export] vs PDF export is described as using PDFKit and optionally SVG-to-PDFKit. [graph-nexus-integrations-third-party-libraries]"*
- **Kiểm tra trang gốc:** `features-pdf-export` dòng 20 *"None. The PDF writer is built into Nexus…"*; `about-security` dòng 27 *"…requires importing PDFKit and optionally SVG-to-PDFKit…"*; `integrations-third-party-libraries` dòng 25 *"PDF export uses PDFKit…"*; `installing-upgrading` dòng 74 *"Required for PDF export"*. Mâu thuẫn có thật (1 trang vs 3 trang).

**Nhận xét:** wiki thấy được mâu thuẫn vì `compile_topic` đặt fact của trang thành viên (`features-pdf-export`) cạnh `related_facts` từ trang khác trong cùng một prompt; flat/agentic chỉ trả lời một phía. Trong 11 dòng có chữ "conflict" ở `_lint.md`, ≈7 là mâu thuẫn thật, 2 khác phạm vi sản phẩm, 2 dương tính giả do `build()` lọc theo từ khoá (*"…do not conflict"*). Topic lớn bị nén mạnh: `timeline-component` (27 trang, 240 fact) chỉ còn 43 gạch đầu dòng (≈18%), 6/27 trang không được trích; topic 2–3 trang giữ ≈85–95%.

## 5. Knowledge graph

**1,019 node / 3,567 cạnh** (`--no-llm`: 398 / 1,398). **Chi phí index:** 110 lời gọi strong, 116,749 / 72,184 token, **$1.10**.

| Lớp | Node | Cạnh |
|---|---|---|
| (a) deterministic | Symbol 266, Page 110, Section 11, Object 11 | MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95 (1,242) |
| (b) llm | Entity 621 (Feature 210, Value 102, Option 99, …) | CONFIGURED_BY 223, PART_OF 198, REQUIRES 143, DEFAULT_IS 106, khác 92 (762) |
| (c) derived | — | MENTIONED_IN 1,039, RELATED 524 (156 khi `--no-llm`) (1,563) |

- **Tỉ lệ loại:** 23/785 (2.9%): sai ontology 2.8% (JSON lệch trường: quan hệ nằm trong `head_type`), sai evidence 0.1%.
- **3 triple hữu ích:** `PDF export —REQUIRES→ PDFKit` (`about-security`); `closed groups —REPLACED_BY→ lens` (`timeline-js-migration`, đáp án q13, khó tìm bằng từ khoá); `cross-origin images —INCOMPATIBLE_WITH→ chart.export` (`best-practices-cross-origin-images-cors`).
- **1 triple sai lọt lưới:** `view3d —IGNORES→ map mode` (evidence *"`view3d` is ignored while a map is shown"*): đảo chiều, đúng phải là `map mode —IGNORES→ view3d`. Lọt vì `evidence_ok` chỉ kiểm tra trích dẫn có thật, không kiểm tra chiều hay nghĩa của quan hệ.

**Nhận xét:** lớp LLM ($1.10) thêm 621 node, 762 cạnh và tăng RELATED 3.4×. Ontology không có quan hệ phủ định, nên graph có 7 triple `PDF export —REQUIRES→ …` nhưng không triple nào cho phía "không cần thư viện" của `features-pdf-export`: graph chỉ thấy một phía của q11.

## 6. GraphRAG

Seed = nhãn khớp nguyên từ (dài trước, bỏ tên sản phẩm `nexus`) + 3 trang BM25; BFS 2 hop hai chiều, bỏ cạnh cấu trúc, không mở rộng qua node bậc > 40; context = 40 fact + 6 đoạn văn bản.

- **q11:** subgraph 114 node / 271 cạnh, chạm 32 trang. 6 đoạn văn bản **trùng hệt flat top-6** (`integrations-third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `features-chart-export`, `features-pdf-export`); khác biệt duy nhất là ≈40 dòng fact, gồm 7 triple `REQUIRES` củng cố phía PDFKit. Kết quả ở mục 7: graph vẫn trả lời một phía (0.5).
- **Bỏ hub cut-off:** subgraph trung bình 253 → 489 node (q11: 114 → 248), nhưng context gần như không đổi (9,753 vs 9,669 ký tự; q11 giữ nguyên 6 đoạn) và recall không đổi (0.98). Bước xếp hạng sau BFS (40 fact, 3 trang BM25 ưu tiên) quyết định context; cut-off chủ yếu tiết kiệm tính toán.

## 7. Benchmark

150/150 lượt, 0 lỗi; generator = judge = `cx/gpt-5.6-terra`.

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 40% | 0% | 9.13 | 1.0 | 51 / 295 | 0.0036 | 0 |
| flat | 92% | 93% | 2.74 | 1.0 | 999 / 55 | 0.0027 | 0 |
| agentic | 92% | 92% | 7.37 | 2.6 | 2738 / 178 | 0.0030 | 0 |
| wiki | 86% | 98% | 2.91 | 1.0 | 2211 / 62 | 0.0052 | 0 |
| graph | 92% | 98% | 2.73 | 1.0 | 2492 / 61 | 0.0057 | 0 |
| hybrid | 90% | 98% | 2.78 | 1.0 | 2504 / 57 | 0.0057 | 0 |

| Loại | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| single_hop (13) | 42% | 92% | 92% | 85% | 92% | 88% |
| multi_hop (4) | 50% | 100% | 88% | 100% | 100% | 88% |
| cross_component (3) | 67% | 100% | 100% | 67% | 83% | 100% |
| aggregation (2) | 0% | 75% | 100% | 75% | 100% | 100% |
| conflict (1) | 50% | 50% | 50% | **100%** | 50% | 50% |
| unanswerable (2) | 0% | 100% | 100% | 100% | 100% | 100% |

**Bootstrap 95% (1,000 lần, hiệu accuracy):** graph − flat +0.00 [−0.10, +0.10]; hybrid − flat −0.02 [−0.10, +0.06]; agentic − flat +0.00 [−0.06, +0.06]; wiki − flat −0.06 [−0.20, +0.06]; flat − closed_book +0.52 [+0.36, +0.66]. Chỉ khoảng cuối không chứa 0.

1. **Thắng theo loại câu:** không ai thắng rõ ở `single_hop` (flat/agentic/graph 92%, flat rẻ nhất) và `multi_hop` (flat/wiki/graph 100%). Graph/hybrid/agentic thắng `aggregation` nhờ q07 (flat bỏ sót betweenness → 0.5), nhưng graph thua flat ở `cross_component` (q14). Wiki thắng `conflict` (q11: 1.0, các hệ thống khác 0.5). Mọi hệ thống có truy hồi đều từ chối đúng câu `unanswerable`. Ở nhóm `multi_hop + cross_component + conflict`, flat 94% còn graph/hybrid 88%, nên không đạt mức "hơn flat 15 điểm %".
2. **Recall và accuracy:** chỉ giải thích một phần. 19 lượt recall = 1 mà điểm < 1 (q11 ở flat/graph/hybrid: đủ 3 trang gold nhưng chỉ nêu phía PDFKit; q12 thiếu ý "xuất SVG"; q09 ở wiki: bài wiki đã nén mất chi tiết → từ chối sai). 7 lượt recall 0.5 mà vẫn đúng (q09, q10, q18): một trang gold đã đủ. Recall 0.98 của graph và wiki phản ánh độ phủ chứ không phải lượng thông tin: `pages` của graph trung bình 16.7 trang/câu (nhiều trang chỉ góp một trích dẫn ≤ 25 từ), của wiki 15.3 (mọi slug được trích trong 6 đoạn wiki lấy về), so với 3.6 của flat.
3. **Hoà vốn:** N = chi phí index / (chi phí/câu flat − chi phí/câu hệ thống). Wiki: $0.58 / ($0.00266 − $0.00517) → mẫu số âm → **không bao giờ hoà vốn**; graph/hybrid: $1.10 / (−$0.0030) → **không bao giờ**. Context của wiki/graph dài hơn flat 2.2–2.5× nên mỗi câu còn đắt hơn, trong khi accuracy không cao hơn.
4. **Kiểm tra tay 5 câu: đồng ý 5/5.**

| Lượt | Judge | Nhận xét |
|---|---|---|
| closed_book q10 | 1.0 | Đúng kết luận "không dùng chung được", thiếu chi tiết `view3d` bị bỏ qua; có thể cân nhắc 0.5 |
| closed_book q03 | 1.0 | Đủ cả "organic" và "force-directed" |
| wiki q11 | 1.0 | Nêu cả hai phía và gọi rõ là mâu thuẫn |
| wiki q09 | 0.0 | Từ chối sai dù tài liệu có thông tin |
| graph q22 | 1.0 | Đủ ý; `parentAggregate` là chi tiết đúng |

Nhưng judge **không nhất quán**: ở q22, flat và agentic bị chấm 0.5 vì "trả về object thay vì ID" cho cùng nội dung mà graph được 1.0. Judge cùng model với generator có thể tự ưu ái câu trả lời của mình (Panickssery et al. 2024), ưu tiên câu dài (Zheng et al. 2023) và có điểm mù chung. closed_book đúng ở q03/q10 có thể vì đáp án đoán được bằng kiến thức chung về thư viện đồ thị.

**Giới hạn:** 25 câu, 1 lần chạy; mọi khoảng tin cậy so với flat đều chứa 0; judge cùng model và đã chấm không nhất quán (q22); chi phí là quy đổi, thực tế $0.

## 8. Khuyến nghị

Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (BM25 + heading chunk có breadcrumb) làm nền tảng mặc định**: không tốn chi phí index, rẻ nhất mỗi câu ($0.00266), độ trễ thấp ngang mức tốt nhất (2.7 s) và accuracy 92%, không kém hệ thống nào một cách có ý nghĩa (mọi khoảng tin cậy so với flat đều chứa 0). Compiled wiki không đáng dùng để trả lời câu hỏi, vì mỗi câu đắt gấp ≈ 1.9× flat và không bao giờ hoà vốn, nhưng đáng chạy định kỳ ($0.58 / lần build) **như công cụ kiểm tra tài liệu**: đây là cách duy nhất phát hiện mâu thuẫn PDF (q11) và `_lint.md` tìm được ≈7 mâu thuẫn thật để đội viết tài liệu sửa tại nguồn. GraphRAG ($1.10 index, gấp ≈ 2.1× chi phí mỗi câu) và agentic (độ trễ ≈ 2.7×) chưa cho thấy lợi ích rõ ràng trên corpus này; chỉ nên thử lại khi có nhiều câu dạng `aggregation`, nhóm duy nhất chúng hơn flat (q07).
