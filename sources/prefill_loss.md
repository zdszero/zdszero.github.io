% Prefill ITPS Loss

## sglang 0.5.23

### GLM 5.2/5.3

**L1 only**

```
CTX            0     0.5     0.6     0.8     0.9    0.95
64         89919  168396  204434  363837  587014  903056
Results saved to cache_hit_test.csv

CTX    EXPECTED     TOTAL     HOST   DEVICE
64     0                0        0        0
64     0.5            0.5        0      0.5
64     0.6         0.5977        0   0.5977
64     0.8         0.7969        0   0.7969
64     0.9         0.8984        0   0.8984
64     0.95        0.9492        0   0.9492
```

**L2 layer first + kernel**

```
CTX            0     0.5     0.6     0.8     0.9    0.95
64         90112  167059  204127  353379  564755  733643
Results saved to cache_hit_test.csv

CTX    EXPECTED     TOTAL     HOST   DEVICE
64     0                0        0        0
64     0.5            0.5      0.5        0
64     0.6         0.5977   0.5977        0
64     0.8         0.7969   0.7969        0
64     0.9         0.8984   0.8984        0
64     0.95        0.9492   0.9492        0
```

**L2 page first + kernel**

```
CTX            0     0.5     0.6     0.8     0.9    0.95
64         90173  168067  204623  352297  568457  807737
Results saved to cache_hit_test.csv

CTX    EXPECTED     TOTAL     HOST   DEVICE
64     0                0        0        0
64     0.5            0.5      0.5        0
64     0.6         0.5977   0.5977        0
64     0.8         0.7969   0.7969        0
64     0.9         0.8984   0.8984        0
64     0.95        0.9492   0.9492        0
```
