# Pretrained Checkpoints

Weights are **not** stored in git. Download from [Google Drive](https://drive.google.com/drive/folders/1XASObE39uaO1KNJmVd_NYTBPWkAdyygS) and place the `.pth` files here.

| File | Node | Features | Config | NRMS ↓ |
|------|------|----------|--------|--------|
| `N28_M1_M8.pth` ★ | N28 | M1 + M8_m1mask + power | `configs/mavi_tsde_m1_m8_n28.json` | 0.0793 |
| `N28_M1_M6.pth` | N28 | M1 + M6_m1mask + power | `configs/mavi_tsde_m1_m6_n28.json` | 0.0792 |
| `N14_M1_TM2.pth` ★ | N14 | M1 + TM2_m1mask + power | `configs/mavi_tsde_tm2_n14.json` | 0.1343 |
| `N14_M1_M6.pth` | N14 | M1 + M6_m1mask + power | `configs/mavi_tsde_m6_n14.json` | 0.1541 |

★ Recommended defaults for N28 and N14.

```bash
mkdir -p checkpoints
# Download *.pth from Google Drive into checkpoints/
```
