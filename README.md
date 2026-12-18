# penumbra-lab

Mô phỏng đồ chơi của **Certify with Cheap Keys, Attend with Exact Ones:
Shadow-Key Mass Certificates for Sparse Attention (Penumbra)**
([arXiv:2612.23910](https://arxiv.org/abs/2612.23910), nộp 15/12/2026):
sparse attention chứng nhận được khối lượng attention giữ lại bằng cách
chặn khối lượng của key bị bỏ qua, nhưng bound từ tóm tắt nhiều key tính
mọi key ở điểm cao nhất có thể của tóm tắt nên chứng nhận ép tính exact
hầu hết key. Penumbra giữ một bản **shadow 4-bit của từng key kèm norm sai
số đã lưu**, cho mỗi key bị bỏ qua một khoảng điểm rộng đúng bằng sai số
lượng tử hoá của nó; branch-and-bound trên cây chunk ngữ nghĩa cho
certificate deterministic từng hàng. Bài báo báo trên Llama-3.1-8B-Instruct
ở τ=0,90 chỉ tính exact 31,8% attention so với 72,6% của tree bounds thuần,
prefill nhanh 2,02×, decode 128K đạt 9,2 vs 8,1 token/s với −29% lưu lượng
PCIe (số tác giả công bố, chưa tái lập nguyên trạng — repo này kiểm chứng
cơ chế bằng key/query cụm hoá tổng hợp riêng).

*English summary: clustered synthetic keys/queries, exact-set size needed
to certify kept attention mass τ under oracle / per-key shadow (b-bit +
stored error norm, Cauchy bound) / chunk-summary tree bounds; Cauchy slack
vs dimension, bit-width cost trade-off, probabilistic z-bounds, quantizer
clipping, stale shadows, batch union blow-up, value-norm output error, and
greedy-vs-optimal selection.*

## Mô hình

- Key cụm hoá: `N=4096`, `d=64`, 64 cụm Gaussian (tâm mang `share=0,5`
  phương sai), query căn theo một cụm, điểm `s = q·k/√d`, khối lượng là
  softmax theo `s`. Certificate mức τ: tập exact `E` sao cho
  `Σ_{i∉E} exp(ub_i) ≤ (1−τ)/τ · Σ_{i∈E} exp(s_i)` với `ub_i ≥ s_i`.
- Bound: oracle (`ub=s`); shadow b-bit từng key
  (`ub = q·k̂/√d + ‖q‖·‖k−k̂‖/√d`); tree chunk m key dùng chung
  `ub = q·centroid/√d + ‖q‖·max_radius/√d`; point-estimate (không có số
  hạng sai số — không sound); z-bound xác suất
  `ub = q·k̂/√d + z·‖q‖·‖k−k̂‖/d` (bound deterministic ứng z=√d).
- Chọn exact set greedy theo `ub` giảm dần; có công thức tối ưu chính xác
  để đối chiếu (bảng 13).

## Phát hiện chính (benchmark 13 bảng, ~10 giây)

- **Shadow thắng tree áp đảo trong hình học này, nhưng tree ở đây gần như
  rỗng**: τ=0,9 oracle 0,67% exact, shadow-4bit 1,42%, shadow-3bit 6,89%,
  shadow-2bit 57,0%; tree chunk 16/64/256 cần 97,7%/99,8%/100%. Ngay cả
  cụm rất chặt (share=0,98) tree-64 vẫn 87,2% trong khi shadow-4 chỉ
  1,50%. Bound tóm tắt chết vì bán kính chunk nhân ‖q‖ qua Cauchy — mọi
  key trong chunk bị tính ở điểm tệ nhất. (Bài báo tree bounds 72,6% trên
  model thật: thang điểm/tóm tắt của họ khác; kết luận ở đây là về cơ chế
  bound, không phải phủ định số liệu của họ.)
- **Độ lỏng Cauchy là giá của tính deterministic**: `|q·e|/(‖q‖‖e‖)` trung
  bình ≈ 0,79/√d mọi d (p99 ≈ 2,5× trung bình), nên khoảng shadow rộng
  hơn sai số điểm điển hình ~√d lần. Hệ quả: certificate τ=0,9 thực giữ
  trung bình 98,1% khối lượng (min 97,4%) — chứng nhận 90% nhưng giao
  98%. z-bound: z=1 đã không vi phạm lần nào trong 512 query (min mass
  90,5%) với exact 0,85% so với 1,97% deterministic trên cùng mẫu; point
  estimate (z=0) vi phạm 52,9% hàng, min mass 87,9%. Tính deterministic
  tốn khoảng 2,3× exact set so với z=1 trong mô hình này.
- **Số bit tối ưu phụ thuộc giá chấm shadow**: exact giảm 57,0% → 6,89% →
  1,42% → 0,80% khi bit 2→3→4→6 (oracle 0,67%), nhưng chấm shadow mọi
  key tốn bits/16 theo mô hình chi phí tuyến tính: tổng tối thiểu ở
  3 bit (0,256) sát 4 bit (0,264); nếu chấm shadow rẻ hơn (hệ số α≤0,5,
  ví dụ int4 tensor core) tối ưu chuyển sang 4 bit. 1 bit vô dụng
  (99,8% exact).
- **Vách đá theo τ và nhiệt độ**: shadow-4 exact 0,55% @τ=0,5 → 1,42%
  @0,9 → 9,34% @0,99 (oracle 0,14%→0,67%→2,40%). Query nguội (qscale
  0,5) oracle đã cần 71,9% — certificate không cứu được attention phẳng;
  qscale 4 oracle 0,18% nhưng shadow-4 đứng 0,74% (sàn do bound).
- **Quy mô N**: cố định 64 cụm, số key exact shadow-4 tăng 21 → 58 → 257
  → 1177 khi N 512→65536 (tỉ lệ 4,0%→1,8%): tỉ lệ đẹp dần nhưng số tuyệt
  đối tăng gần tuyến tính ở N lớn vì tổng bound của key bị bỏ qua cộng
  dồn. Nếu số cụm tăng theo N (64 key/cụm) thì N=65536 shadow-4 vọt lên
  13,5% — khối lượng trải ra nhiều cụm gần cực đại.
- **Clipping lượng tử hoá gần như không giúp**: clip 0,9 giảm exact
  1,42%→1,35% (err norm 0,808→0,786), clip ≤0,8 hại nhanh (0,5 → 12,8%)
  vì sai số tọa độ bị clip chi phối norm đã lưu. Certificate vẫn sound
  mọi clip nhờ lưu norm sai số thật.
- **Shadow cũ (stale) được độ lỏng hấp thụ — tới một ngưỡng**: key trôi
  drift 0,3/tọa độ (30% độ lệch chuẩn key) vẫn 0 vi phạm, min mass
  97,4%→95,7%; drift 0,5 min 91,3%; drift 1,0 vi phạm 87,5%. Đệm err norm
  theo bất đẳng thức tam giác để khôi phục soundness thì đắt: drift 0,1
  exact 1,42%→5,16%, drift 0,3 → 35,3%.
- **Union theo batch là điểm gãy của kernel dùng chung tile**: per-row
  ~1,5% nhưng union exact set của 64 query khác cụm là 56,5% (37×
  per-row); 64 query cùng cụm vẫn union 30,1% (per-row 2,74%). Certificate
  từng hàng rẻ không tự động thành kernel batch rẻ.
- **Khối lượng giữ ≠ sai số đầu ra**: sai số tương đối đầu ra 20,0%
  @τ=0,5, 2,47% @0,9, 0,19% @0,99; value norm tương quan đối kháng với
  điểm (key bị bỏ mang value lớn) chỉ nâng lên 3,11% @0,9 trong mô hình
  này.
- **Greedy theo ub gần như tối ưu**: bất đẳng thức certificate viết lại
  thành `Σ_{i∈E}(exp(ub_i)+r·exp(s_i)) ≥ Σ exp(ub_i)`, `r=(1−τ)/τ`, nên
  tập tối ưu cỡ k là top-k theo `exp(ub_i)+r·exp(s_i)` (khóa chọn cần
  `s_i` thật — dùng lower bound shadow làm proxy được). Greedy theo ub
  thuần khớp tối ưu 100% ở N=16 hình học thật và 99,6% ngay cả slack
  đối kháng độc lập (gap tối đa 1 key).

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests   # 19 test
PYTHONPATH=. python3 benchmarks/bench_penumbra.py    # 13 bảng, ~10 giây
```

## Giới hạn

Key/query Gaussian cụm hoá, không phải KV thật; bound tree ở đây là dạng
centroid + bán kính cực đại qua Cauchy (bài báo có thể dùng tóm tắt chặt
hơn); mô hình chi phí tuyến tính theo bit là giả định minh hoạ; chưa mô
phỏng branch-and-bound chia node/sharpen từng phần của bài báo — chọn
exact set trực tiếp từ bound đầy đủ. Hướng v0.2: shadow + sketch hướng sai
số (chiếu e lên ít chiều để siết Cauchy), bound theo tọa độ/nhóm kênh,
certificate cho output thay vì mass, batch tile dùng chung có ngân sách,
key thật từ model nhỏ.
