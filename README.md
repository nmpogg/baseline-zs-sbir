# Baseline cho ZS-SBIR

Mô hình dùng bản phác thảo (sketch) để truy hồi ảnh cùng lớp (photo). Hai nhánh thị giác dùng prompt riêng. Bộ mã hóa văn bản CLIP được đóng băng và tạo vector đại diện cho từng lớp huấn luyện theo mẫu `a photo of a {}.`.

## Thư viện

Chạy từ thư mục gốc của repo.

```powershell
pip install -r requirements.txt
python experiments/train.py --help
```

## Dữ liệu

`--root` trỏ tới thư mục chứa trực tiếp `sketch/` và `photo/`. Ví dụ với Sketchy:

```text
datasets/Sketchy/
├── sketch/
│   ├── cup/001.png
│   └── swan/001.png
└── photo/
    ├── cup/001.jpg
    └── swan/001.jpg
```
## Huấn luyện

```powershell
python experiments/train.py --dataset sketchy_2 --root datasets/Sketchy --split zs --exp_name baseline
```

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--n_prompts` | 3 | Số prompt token cho mỗi nhánh |
| `--lr_prompt` | 1e-5 | Learning rate của prompt |
| `--lr_ln` | 1e-6 | Learning rate của các tham số thị giác được cập nhật |
| `--batch_size` / `--test_batch_size` | 32 / 256 | Batch size khi train và validation |
| `--max_epochs` | 20 | Số epoch tối đa |
| `--precision` | 16-mixed | Độ chính xác khi huấn luyện |
| `--sanity_steps` | -1 | Chạy toàn bộ validation trước khi train. Dùng 0 để bỏ qua |

Loss mặc định là **triplet + 0.5 × classification + 0.5 × NT-Xent**. Triplet dùng khoảng cách cosine với margin 0.3. Classification cộng cross-entropy của sketch và photo. NT-Xent dùng nhiệt độ 0.07. Điều chỉnh từng hệ số bằng `--triplet_weight`, `--cls_weight` và `--nt_xent_weight`.

Ví dụ chạy một epoch không dùng NT-Xent:

```powershell
python experiments/train.py --exp_name no_nt_xent --nt_xent_weight 0 --max_epochs 1 --sanity_steps 0
```

## Validation và checkpoint

Với `--split zs`, sketch và ảnh truy hồi đều thuộc các lớp chưa thấy khi train. Với `--split gzs`, tập ảnh truy hồi có thêm ảnh từ các lớp đã thấy. Thêm `--fast_eval` để tăng tốc quá trình validation.

| `--dataset` | mAP | Precision |
| --- | --- | --- |
| `sketchy_1` | mAP@all | P@100 |
| `sketchy_2` | mAP@200 | P@200 |
| `tuberlin` | mAP@all | P@100 |
| `quickdraw` | mAP@all | P@200 |

Trainer lưu checkpoint tốt nhất theo mAP vào `checkpoints/<exp_name>/best.ckpt` và trạng thái gần nhất vào `last.ckpt`. Để tiếp tục lần chạy mặc định, giữ nguyên cấu hình mô hình và dữ liệu:

```powershell
python experiments/train.py --ckpt_path checkpoints/baseline/last.ckpt
```

Xem log bằng `tensorboard --logdir logs`.
