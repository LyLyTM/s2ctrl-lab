# s2ctrl-lab

Census và kiểm chứng nội bộ số liệu abstract **S²Ctrl: Speculative
Steering for Non-Blocking VLA Control** (arXiv:2612.45130, nộp
28/12/2026; Chujie Wang, Yuhao Pan, Sibo He, Zien Wang, Wenchao Xu,
Xi Chen, Chu He). Lab này **không tái lập hệ gốc**; nó hình thức hoá
những gì abstract công bố bằng số học chính xác (`fractions.Fraction`,
thư viện chuẩn thuần), tách rõ chặn suy ra được, mô hình đồ chơi, và
điều abstract không nêu.

## Số liệu abstract dùng ở đây

- S²Ctrl: VLA thực thi liên tục, VLM độc lập suy luận lookahead bất
  đồng bộ, module **CTSA** (Cross-Temporal Semantic Alignment) chọn lọc
  áp tín hiệu steering theo trạng thái thực thi hiện tại. Cả hai mô
  hình nền đóng băng, chỉ huấn luyện **1,71 triệu tham số**.
- **10.000 paired episodes** trên LIBERO và LIBERO-Pro: tỉ lệ thành
  công trung bình của π0.5 tăng **+3,31 điểm phần trăm** qua **4 nhiễu
  tổng quát hoá**, trong đó trung bình **+7,15 điểm** dưới nhiễu vị
  trí và nhiễu nhiệm vụ; hiệu năng in-distribution "tương đương"
  (không kèm số).
- Ablation: CTSA giảm can thiệp gây hại **90,4%**.
- Chuyển giao qua các VLM/VLA khác không huấn luyện lại (không nêu số
  tổ hợp). Abstract không nêu: điểm tuyệt đối/baseline, điểm từng
  nhiễu, mẫu số riêng của từng nhiễu, tỉ lệ can thiệp gây hại gốc, độ
  trễ VLM hay tần số vòng điều khiển.

## Phát hiện chính

- **Hai nhiễu còn lại hàm ý âm nếu trọng số đều**: trung bình 4 nhiễu
  +3,31 và trung bình vị trí+nhiệm vụ +7,15 cho hai nhiễu kia
  (4·3,31 − 2·7,15)/2 = **−0,53 điểm**. Khoảng làm tròn hai chữ số
  [−0,545; −0,515) vẫn âm — không phải artefact làm tròn. Tổng quát:
  nếu vị trí+nhiệm vụ chiếm trọng số w của pool, hai nhiễu kia trung
  bình (3,31 − 7,15w)/(1−w), chỉ không âm khi **w ≤ 331/715 ≈ 46,29%**
  — trọng số đều (50%) vượt ngưỡng này. Gain vị trí+nhiệm vụ gấp
  715/331 ≈ **2,16 lần** trung bình chung.
- **Pháp y mẫu số**: +3,31% của 10.000 = đúng **331** thành công ròng;
  +7,15% của 5.000 = 357,5 không nguyên, nên pool vị trí+nhiệm vụ
  không đúng một nửa 10.000, hoặc con số là trung bình của các trung
  bình đã làm tròn. Mẫu số từng nhiễu không được nêu.
- **Đồ chơi McNemar**: nếu +3,31 điểm trải trên toàn bộ 10.000 paired
  episodes, z ≥ 331/√10.000 = **3,31** bất kể cách chia cặp bất đồng
  (ngưỡng ý nghĩa cần số bất đồng < ~28.520 > 10.000). Nhưng nếu mẫu
  số nhiễu nhỏ hơn nhiều (n=2.500, ròng 83) thì z xấu nhất chỉ 1,66 —
  độ chắc thống kê phụ thuộc mẫu số bị giấu.
- **−90,4% can thiệp hại là tương đối**: còn lại 12/125 = 9,6%, ít
  hơn 125/12 ≈ 10,42 lần; nhưng lợi ích tuyệt đối không xác định khi
  thiếu tỉ lệ gốc — gốc 1% tiết kiệm 0,904 điểm, gốc 10% tiết kiệm
  9,04 điểm. Giảm đúng 90,4% nguyên vẹn cần số can thiệp hại gốc là
  bội của 125.
- **Trần baseline và phần lỗi bị cắt**: baseline trung bình ≤ 96,69%,
  vị trí+nhiệm vụ ≤ 92,85%. +3,31 điểm cắt 6,62% số thất bại từ
  baseline 50% nhưng 33,1% từ baseline 90%; +7,15 điểm cắt tới 71,5%
  từ baseline 90%. Không baseline thì hiệu ứng tương đối tự do.
- **"Tương đương" in-distribution có thể nuốt gain**: nếu episode bị
  nhiễu chiếm tỉ lệ f khi triển khai, suy giảm in-distribution
  −3,31f/(1−f) điểm là hoà vốn — f=10% chỉ cần **−0,368 điểm** ẩn
  trong chữ "tương đương" là xoá sạch gain tiêu đề; f=5% chỉ cần
  −0,174 điểm.
- **Quy mô module huấn luyện**: 1,71M tham số = 6,84 MB FP32 /
  3,42 MB BF16 trọng số; đồ chơi 1.710.000/331 ≈ **5.166 tham số cho
  mỗi thành công ròng**. Kích thước VLM/VLA đóng băng không nêu nên
  tỉ lệ huấn luyện của toàn hệ không xác định; độ trễ VLM/tần số điều
  khiển cũng không nêu nên tính "non-blocking" chưa định lượng được
  từ abstract.

## Chạy

```bash
python3 -c "import sys; sys.path.insert(0,'.'); import tests.test_core as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]; print('ok')"
python3 benchmarks/run_benchmarks.py
```

## English summary

Exact-arithmetic census of the S2Ctrl abstract (arXiv:2612.45130):
only 1.71M trainable parameters with both foundation models frozen,
10,000 paired LIBERO/LIBERO-Pro episodes, pi_0.5 up +3.31 points on
average across four generalization perturbations and +7.15 points
under position and task perturbations, CTSA cutting harmful
interventions by 90.4%. The lab shows the other two perturbations
average -0.53 points under equal weighting (rounding interval stays
negative), and stay nonnegative only if position+task carry at most
331/715 ~ 46.29% of the pool; +3.31% of 10,000 is exactly 331 net
successes while +7.15% of 5,000 is non-integer; a worst-case McNemar
z >= 3.31 holds only if the gain spans all 10,000 episodes; the
90.4% harmful-intervention cut leaves 12/125 with absolute benefit
unidentified without a base rate; and a hidden in-distribution
regression of just -0.368 points cancels the headline gain when
perturbed episodes are 10% of deployment. Baselines, per-perturbation
denominators, VLM latency, and control frequency are not stated.
Standard library only; does not reproduce the original system.

## Nguồn

- arXiv:2612.45130 — S²Ctrl: Speculative Steering for Non-Blocking VLA
  Control (abstract, nộp 28/12/2026): https://arxiv.org/abs/2612.45130
