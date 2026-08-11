# SEMICON India Hackathon 2026 — Dataset Audit Report

## 1. Executive Summary & Verification Matrix

| Metric | GT (Ground Truth) | Train NoisyLR | Test NoisyLR |
| :--- | :--- | :--- | :--- |
| **Directory Path** | `<TRAIN_DIR>/GT` | `<TRAIN_DIR>/NoisyLR` | `<TEST_DIR>/NoisyLR` |
| **File Format** | `.npy` | `.npy` | `.npy` |
| **Total Images** | 3200 | 3200 | 400 |
| **Spatial Dimensions (H × W)** | (256, 256) | (128, 128) | (128, 128) |
| **Channels** | 1 | 1 | 1 |
| **Data Type (dtype)** | float32 | float32 | float32 |
| **Pixel Value Range** | [0.0000, 1.0000] | [-0.0992, 1.7142] | [-0.2249, 1.8955] |
| **Mean Value** | 0.4336 | 0.4335 | 0.4488 |
| **Std Deviation** | 0.1917 | 0.2073 | 0.2192 |
| **Value Domain** | Normalized [0, 1] | [0, 255] | [0, 255] |

## 2. Spatial Scale Factor Analysis
- **GT Spatial Resolution**: `(256, 256)`
- **NoisyLR Spatial Resolution**: `(128, 128)`
- **Exact Super-Resolution Scale Factor**: **2.0×** (Downsampling factor from GT to NoisyLR is 2.0× in height and width).

## 3. Train Pair Correspondence & Integrity
- **Total GT Files**: `3200`
- **Total Train NoisyLR Files**: `3200`
- **Perfect Matched Pairs**: `3200`
- **Missing GT Files**: `0`
- **Missing NoisyLR Files**: `0`
- **Corrupted / Unreadable Files**: GT=`0`, Train NoisyLR=`0`, Test NoisyLR=`0`
- **NaN / Inf Values**: GT=`0`, Train NoisyLR=`0`, Test NoisyLR=`0`

## 4. Visual Inspection Notes (Representative Pairs)
- Pair `000000.npy`: GT shape (256, 256) (min=0.0000, max=1.0000) | NoisyLR shape (128, 128) (min=-0.0026, max=1.3258)
- Pair `000001.npy`: GT shape (256, 256) (min=0.0000, max=1.0000) | NoisyLR shape (128, 128) (min=-0.0031, max=1.4091)
- Pair `000002.npy`: GT shape (256, 256) (min=0.0000, max=1.0000) | NoisyLR shape (128, 128) (min=0.0003, max=1.3459)
- Pair `000003.npy`: GT shape (256, 256) (min=0.0000, max=1.0000) | NoisyLR shape (128, 128) (min=-0.0010, max=1.3146)
- Pair `000004.npy`: GT shape (256, 256) (min=0.0000, max=1.0000) | NoisyLR shape (128, 128) (min=-0.0500, max=1.3318)

## 5. Complete Directory Tree
### Directory Trees

```
TRAIN ROOT:
train/
|   __MACOSX/
|   |   train/
|   |   |   GT/
|   |   |   NoisyLR/
|   train/
|   |   GT/
|   |   |-- (3200 files, formats: .npy)
|   |   |   |-- sample: 000000.npy (262272 bytes)
|   |   |   |-- sample: 000001.npy (262272 bytes)
|   |   |   |-- sample: 000002.npy (262272 bytes)
|   |   |   +-- and 3197 more files
|   |   NoisyLR/
|   |   |-- (3200 files, formats: .npy)
|   |   |   |-- sample: 000000.npy (65664 bytes)
|   |   |   |-- sample: 000001.npy (65664 bytes)
|   |   |   |-- sample: 000002.npy (65664 bytes)
|   |   |   +-- and 3197 more files

TEST ROOT:
Test_NoisyLR/
|   __MACOSX/
|   |   NoisyLR/
|   NoisyLR/
|   |-- (400 files, formats: .npy)
|   |   |-- sample: 000000.npy (65664 bytes)
|   |   |-- sample: 000001.npy (65664 bytes)
|   |   |-- sample: 000002.npy (65664 bytes)
|   |   +-- and 397 more files
```


## 6. Key Findings & Strategic Technical Recommendations
1. **Data Format**: The dataset stores raw images as single-channel NumPy `.npy` arrays with `float32` values normalized in the `[0, 1]` domain.
2. **Reconstruction Scale Factor**: GT resolution is `(256, 256)` and NoisyLR resolution is `(128, 128)`, confirming an exact **2.0× spatial upsampling requirement**.
3. **Paired Training Set**: Exactly **3200 paired training images** exist, with 1-to-1 filename correspondence (`000000.npy` ... `003199.npy`).
4. **Test Set**: Exactly **400 test images** exist in `Test_NoisyLR`.
5. **No Data Anomalies**: Zero corrupted files, zero NaN/Inf values, and perfectly consistent array shapes across all training and test images.
